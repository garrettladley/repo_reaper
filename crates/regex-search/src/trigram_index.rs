use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
    sync::OnceLock,
};

use repo_reaper_documents::{DocumentCatalog, DocumentMetadata, DocumentRegistry};
use repo_reaper_regex_plan::literal_pattern;
use repo_reaper_types::DocId;

use super::{
    ExperimentalSparseNgramComparison, FileSystemCorpus, LiteralSearchResult, MmapRegexPostings,
    RegexCandidatePlan, RegexCandidateSelection, RegexCorpus, RegexMatchRef, RegexPostingsError,
    RegexSearchError, RegexSearchMatch, RegexSearchResult, Trigram,
    candidate_mask::{self, Postings},
    matches_from_ranges, plan_pattern, planner,
    sparse_ngram::{SparseNgram, sparse_covering_ngrams, sparse_ngrams},
};

#[derive(Debug)]
pub struct TrigramIndex<C = FileSystemCorpus> {
    corpus: C,
    postings: Postings,
    sparse: OnceLock<SparseIndex>,
    documents: DocumentRegistry,
    doc_ids_by_path: Vec<DocId>,
}

impl TrigramIndex<FileSystemCorpus> {
    pub fn new(root: impl AsRef<Path>) -> Self {
        Self::with_corpus(FileSystemCorpus::new(root.as_ref()))
    }

    /// Stream verified matches in a fixed checkout without retaining the hit list.
    /// Refresh or rebuild the index after changing files.
    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.regex.visit", skip_all, fields(bytes = pattern.len(), documents = self.num_docs())))]
    pub fn visit_borrowed(
        &self,
        pattern: &str,
        mut emit: impl FnMut(RegexMatchRef<'_>) -> std::io::Result<()>,
    ) -> Result<usize, RegexSearchError> {
        let regex = regex::Regex::new(pattern).map_err(RegexSearchError::InvalidPattern)?;
        let paths = self.ordered_paths(self.verification_set(pattern));
        super::engine::visit_paths(paths.into_iter(), &regex, &mut emit).map_err(Into::into)
    }
}

impl<C> TrigramIndex<C>
where
    C: RegexCorpus,
{
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "rr.regex.build", level = "info", skip_all)
    )]
    pub fn with_corpus(corpus: C) -> Self {
        let mut documents = DocumentRegistry::new();
        let mut postings = Postings::new();
        let mut doc_ids_by_path = Vec::new();
        corpus.visit_documents(|doc| {
            let id = insert_document(&mut documents, &mut postings, doc.path, &doc.content);
            doc_ids_by_path.push(id);
        });

        Self {
            corpus,
            postings,
            sparse: OnceLock::new(),
            documents,
            doc_ids_by_path,
        }
    }

    pub fn postings(&self, trigram: &Trigram) -> Option<BTreeSet<DocId>> {
        self.postings
            .get(trigram)
            .map(|rows| rows.iter().map(|&(id, _)| DocId::from_u32(id)).collect())
    }

    fn sparse(&self) -> &SparseIndex {
        self.sparse.get_or_init(|| {
            let mut sparse = SparseIndex::default();
            for &id in &self.doc_ids_by_path {
                match self
                    .document(id)
                    .and_then(|doc| self.corpus.read_document(&doc.path))
                {
                    Some(text) => sparse.add(id, &text),
                    None => {
                        sparse.unavailable.insert(id);
                    }
                }
            }
            sparse
        })
    }

    pub fn document(&self, doc_id: DocId) -> Option<&DocumentMetadata> {
        self.documents.get(doc_id)
    }

    pub fn doc_id(&self, path: &Path) -> Option<DocId> {
        self.documents.doc_id(path)
    }

    pub fn num_docs(&self) -> usize {
        self.documents.len()
    }

    pub fn refresh_document(&mut self, path: impl AsRef<Path>) {
        let path = path.as_ref();
        if let Some(doc_id) = self.remove_document_from_postings(path) {
            self.doc_ids_by_path
                .retain(|indexed_id| *indexed_id != doc_id);
        }

        if let Some(content) = self.corpus.read_document(path) {
            let doc_id = insert_document(
                &mut self.documents,
                &mut self.postings,
                path.to_path_buf(),
                &content,
            );
            self.doc_ids_by_path.push(doc_id);
            if let Some(sparse) = self.sparse.get_mut() {
                sparse.add(doc_id, &content);
            }
        }
    }

    pub fn remove_document(&mut self, path: impl AsRef<Path>) -> bool {
        let Some(doc_id) = self.remove_document_from_postings(path.as_ref()) else {
            return false;
        };

        self.doc_ids_by_path
            .retain(|indexed_id| *indexed_id != doc_id);
        true
    }

    fn remove_document_from_postings(&mut self, path: &Path) -> Option<DocId> {
        let metadata = self.documents.remove(path)?;

        candidate_mask::discard(&mut self.postings, metadata.id);
        if let Some(sparse) = self.sparse.get_mut() {
            sparse.remove(metadata.id);
        }
        Some(metadata.id)
    }

    pub fn candidates_for_literal(&self, literal: &str) -> BTreeSet<DocId> {
        let query_trigrams = trigrams(literal);
        self.planned_candidates_for_regex_plan(&RegexCandidatePlan::And(query_trigrams))
            .candidates
    }

    pub fn candidates_for_regex(&self, pattern: &str) -> BTreeSet<DocId> {
        self.candidates_for_regex_plan(&plan_pattern(pattern))
    }

    pub fn candidates_for_regex_plan(&self, plan: &RegexCandidatePlan) -> BTreeSet<DocId> {
        self.planned_candidates_for_regex_plan(plan).candidates
    }

    pub fn experimental_masked_candidates_for_regex(&self, pattern: &str) -> BTreeSet<DocId> {
        let plain_candidates = self.candidates_for_regex(pattern);
        match literal_pattern(pattern) {
            Some(literal) => candidate_mask::filter(&self.postings, &literal, plain_candidates),
            None => plain_candidates,
        }
    }

    pub fn experimental_masked_candidates_for_literal(&self, literal: &str) -> BTreeSet<DocId> {
        let plain_candidates = self.candidates_for_literal(literal);
        candidate_mask::filter(&self.postings, literal, plain_candidates)
    }

    pub fn experimental_sparse_ngram_candidates_for_literal(
        &self,
        literal: &str,
    ) -> BTreeSet<DocId> {
        let query_ngrams = sparse_covering_ngrams(literal);
        let sparse = self.sparse();
        let mut candidates =
            candidates_for_sparse_ngrams(&query_ngrams, &sparse.postings, &self.doc_ids_by_path);
        candidates.extend(&sparse.unavailable);
        candidates
    }

    pub fn experimental_sparse_ngram_comparison_for_literal(
        &self,
        literal: &str,
    ) -> ExperimentalSparseNgramComparison {
        ExperimentalSparseNgramComparison {
            classic_candidate_count: self.candidates_for_literal(literal).len(),
            sparse_candidate_count: self
                .experimental_sparse_ngram_candidates_for_literal(literal)
                .len(),
            classic_posting_lookups: trigrams(literal).len(),
            sparse_posting_lookups: sparse_covering_ngrams(literal).len(),
            classic_index_key_count: self.postings.len(),
            sparse_index_key_count: self.sparse().postings.len(),
            classic_update_token_count: trigrams(literal).len(),
            sparse_update_token_count: sparse_ngrams(literal).len(),
        }
    }

    pub fn planned_candidates_for_regex(&self, pattern: &str) -> RegexCandidateSelection {
        self.planned_candidates_for_regex_plan(&plan_pattern(pattern))
    }

    pub fn planned_candidates_for_regex_plan(
        &self,
        plan: &RegexCandidatePlan,
    ) -> RegexCandidateSelection {
        planner::plan_candidates(plan, &self.postings, &self.doc_ids_by_path)
    }

    pub fn write_mmap_postings(
        &self,
        directory: impl AsRef<Path>,
    ) -> Result<(), RegexPostingsError> {
        MmapRegexPostings::write_masked(directory, &self.postings)
    }

    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.regex.literal", level = "info", skip_all, fields(bytes = literal.len(), documents = self.num_docs())))]
    pub fn search_literal(&self, literal: &str) -> LiteralSearchResult {
        if literal.is_empty() {
            return LiteralSearchResult {
                candidate_count: 0,
                matches: Vec::new(),
            };
        }

        let candidates = self.experimental_masked_candidates_for_literal(literal);
        self.verify(candidates, |path, content, out| {
            let ranges = content
                .match_indices(literal)
                .map(|(start, text)| start..start + text.len());
            out.extend(matches_from_ranges(path, content, ranges).map(|m| m.into_owned()));
        })
    }

    /// Use the conservative plan for general patterns and positional hints for
    /// exact literals. Every retained document still goes through the matcher.
    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.regex.indexed", level = "info", skip_all, fields(bytes = pattern.len(), documents = self.num_docs())))]
    pub fn search_regex(&self, pattern: &str) -> Result<RegexSearchResult, RegexSearchError> {
        let regex = regex::Regex::new(pattern).map_err(RegexSearchError::InvalidPattern)?;
        Ok(
            self.verify(self.verification_set(pattern), |path, content, out| {
                let ranges = regex.find_iter(content).map(|m| m.range());
                out.extend(matches_from_ranges(path, content, ranges).map(|m| m.into_owned()));
            }),
        )
    }

    fn verification_set(&self, pattern: &str) -> BTreeSet<DocId> {
        match literal_pattern(pattern) {
            Some(literal) => self.experimental_masked_candidates_for_literal(&literal),
            None => self.candidates_for_regex(pattern),
        }
    }

    fn ordered_paths(&self, candidates: BTreeSet<DocId>) -> Vec<&Path> {
        let mut paths = candidates
            .into_iter()
            .filter_map(|id| self.document(id).map(|doc| doc.path.as_path()))
            .collect::<Vec<_>>();
        paths.sort_unstable();
        paths
    }

    fn verify(
        &self,
        candidates: BTreeSet<DocId>,
        verify: impl Fn(&Path, &str, &mut Vec<RegexSearchMatch>),
    ) -> LiteralSearchResult {
        let candidate_count = candidates.len();
        #[cfg(feature = "tracing")]
        tracing::info!(candidates = candidate_count, "verifying candidates");
        let mut matches = Vec::new();
        for path in self.ordered_paths(candidates) {
            if let Some(content) = self.corpus.read_document(path) {
                verify(path, &content, &mut matches);
            }
        }
        LiteralSearchResult {
            candidate_count,
            matches,
        }
    }
}

#[derive(Default, Debug)]
struct SparseIndex {
    postings: HashMap<SparseNgram, BTreeSet<DocId>>,
    unavailable: BTreeSet<DocId>,
}

impl SparseIndex {
    fn add(&mut self, id: DocId, content: &str) {
        for gram in sparse_ngrams(content) {
            self.postings.entry(gram).or_default().insert(id);
        }
    }

    fn remove(&mut self, id: DocId) {
        self.unavailable.remove(&id);
        self.postings.retain(|_, rows| {
            rows.remove(&id);
            !rows.is_empty()
        });
    }
}

fn insert_document(
    documents: &mut DocumentRegistry,
    postings: &mut Postings,
    path: std::path::PathBuf,
    content: &str,
) -> DocId {
    let id = documents.insert_or_update(
        path,
        content.chars().count().saturating_sub(2),
        content.len() as u64,
    );
    candidate_mask::add(postings, id, content);
    id
}

pub fn trigrams(content: &str) -> Vec<Trigram> {
    let mut grams = Vec::new();
    candidate_mask::visit(content, |gram, _, _| grams.push(gram));
    grams
}

fn candidates_for_sparse_ngrams(
    query_ngrams: &[SparseNgram],
    postings: &HashMap<SparseNgram, BTreeSet<DocId>>,
    all_doc_ids: &[DocId],
) -> BTreeSet<DocId> {
    let Some((first, rest)) = query_ngrams.split_first() else {
        return all_doc_ids.iter().copied().collect();
    };

    let Some(first_postings) = postings.get(first) else {
        return BTreeSet::new();
    };

    let mut candidates = first_postings.clone();
    for ngram in rest {
        let Some(next_postings) = postings.get(ngram) else {
            return BTreeSet::new();
        };
        candidates = candidates
            .intersection(next_postings)
            .copied()
            .collect::<BTreeSet<_>>();
    }

    candidates
}
