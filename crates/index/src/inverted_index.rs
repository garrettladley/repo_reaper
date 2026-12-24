mod live;

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    path::{Path, PathBuf},
    sync::OnceLock,
};

use repo_reaper_documents::{DocumentCatalog, DocumentMetadata, DocumentRegistry};
pub use repo_reaper_search_kernel::PositionList;
use repo_reaper_tokenizer::Config;
use repo_reaper_types::{DocId, DocumentField, Term};

pub use crate::posting::TermDocument;
use crate::{
    OwnedPostingList,
    corpus::{FileSystemIndexCorpus, IndexCorpus, IndexCorpusDocument, SkippedDocument},
    fields::Selection,
    idf,
    processed::{DocumentTerms, ProcessedDocument},
};

/// How to analyze documents independently of the requested vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum IndexMode {
    /// Unfielded frequencies from the configured n-gram analyzer.
    Plain,
    /// Language-independent hints and lexical fields, without parsing.
    Lexical,
    /// Parsed fields and positions, without copies of syntax captures.
    Ranked,
    /// Also keep the captured text and source spans for programmatic inspection.
    Fielded,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CorpusStats {
    pub document_count: usize,
    pub total_token_count: u64,
    pub vocabulary_size: usize,
    pub singleton_term_count: usize,
    pub high_frequency_terms: Vec<TermFrequencySummary>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TermFrequencySummary {
    pub term: String,
    pub collection_frequency: usize,
    pub document_frequency: usize,
}

#[derive(Debug)]
pub struct IndexBuildResult {
    pub index: InvertedIndex,
    pub report: IndexBuildReport,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexBuildReport {
    pub indexed_document_count: usize,
    pub skipped_documents: Vec<SkippedDocument>,
}

impl IndexBuildReport {
    pub fn skipped_document_count(&self) -> usize {
        self.skipped_documents.len()
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct InvertedIndex<R = DocumentRegistry> {
    postings: HashMap<Term, OwnedPostingList>,
    documents: R,
    // Only cosine scoring needs a full pass over the postings.
    #[serde(skip)]
    document_norms: OnceLock<HashMap<DocId, f64>>,
    #[serde(skip)]
    updates: Option<Box<live::LiveRows>>,
}

/// Term-local replacements for a search over a fixed, edited snapshot.
pub struct PostingOverlay {
    retired: HashSet<DocId>,
    additions: HashMap<Term, OwnedPostingList>,
}

impl PostingOverlay {
    /// Consume the replacements for one term. A removed document may have
    /// contained a term that occurs nowhere in its replacement.
    pub fn resolve(
        &mut self,
        term: &Term,
        base: Option<OwnedPostingList>,
    ) -> Option<OwnedPostingList> {
        let additions = self.additions.remove(term);
        let Some(mut list) = base else {
            return additions;
        };
        // A few edits of a long list can be removed by ID. Keep rows
        // that will be overwritten in place to avoid moving their tails.
        let count = self.retired.len();
        if count == 1 || (count <= 32 && count * 8 < list.len()) {
            for id in &self.retired {
                if !additions.as_ref().is_some_and(|new| new.contains_key(id)) {
                    list.remove(*id);
                }
            }
        } else if count != 0 {
            list.discard(&self.retired);
        }
        if let Some(changes) = additions {
            list.upsert_all(changes);
        }
        (!list.is_empty()).then_some(list)
    }
}

#[cfg(any(test, feature = "test-support"))]
type TestDocumentSpec<'a> = (&'a str, &'a [(&'a str, u32)], u64);

impl InvertedIndex<DocumentRegistry> {
    pub fn from_parts(
        postings: HashMap<Term, OwnedPostingList>,
        documents: DocumentRegistry,
    ) -> Self {
        Self {
            postings,
            documents,
            document_norms: OnceLock::new(),
            updates: None,
        }
    }

    /// Apply file changes to the complete catalog without loading the old
    /// posting lists. The caller must resolve each requested term once with
    /// the returned overlay before it can be used for ranking.
    pub fn project_changes(
        documents: DocumentRegistry,
        removed: &[PathBuf],
        changed: Vec<IndexCorpusDocument>,
        config: &Config,
        mode: IndexMode,
    ) -> (Self, PostingOverlay) {
        let mut index = Self::from_parts(HashMap::new(), documents);
        let retired = index.apply_batch(removed, changed, config, mode);
        let additions = std::mem::take(&mut index.postings);
        (index, PostingOverlay { retired, additions })
    }

    pub fn documents_iter(&self) -> impl Iterator<Item = (&DocId, &DocumentMetadata)> {
        self.documents.documents_iter()
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn from_documents(docs: &[(&str, &[(&str, u32)])]) -> Self {
        Self::from_documents_with_sizes(
            &docs
                .iter()
                .map(|(path, terms)| (*path, *terms, 0))
                .collect::<Vec<_>>(),
        )
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn from_documents_with_sizes(docs: &[TestDocumentSpec<'_>]) -> Self {
        let mut documents = DocumentRegistry::new();
        let mut postings: HashMap<Term, OwnedPostingList> = HashMap::new();

        for &(path, terms, file_size_bytes) in docs {
            let total_len: usize = terms.iter().map(|(_, c)| *c as usize).sum();
            let doc_id = documents.insert_or_update(path.into(), total_len, file_size_bytes);

            for &(term, freq) in terms {
                postings
                    .entry(Term(term.to_string()))
                    .or_default()
                    .insert(doc_id, TermDocument::unfielded(total_len, freq as usize));
            }
        }

        InvertedIndex {
            postings,
            documents,
            document_norms: OnceLock::new(),
            updates: None,
        }
    }

    pub fn new<P, F>(root: P, transform_fn: F, drop_prefix: Option<P>) -> Self
    where
        P: AsRef<Path>,
        F: Fn(&str) -> HashMap<Term, u32> + Sync,
    {
        Self::build(root, transform_fn, drop_prefix).index
    }

    pub fn build<P, F>(root: P, transform_fn: F, drop_prefix: Option<P>) -> IndexBuildResult
    where
        P: AsRef<Path>,
        F: Fn(&str) -> HashMap<Term, u32> + Sync,
    {
        let corpus = FileSystemIndexCorpus::new(root, drop_prefix);
        Self::from_corpus(&corpus, transform_fn)
    }

    pub fn from_corpus<C, F>(corpus: &C, transform_fn: F) -> IndexBuildResult
    where
        C: IndexCorpus,
        F: Fn(&str) -> HashMap<Term, u32> + Sync,
    {
        Self::build_with(corpus, |doc| ProcessedDocument::plain(doc, &transform_fn))
    }

    pub fn new_fielded<P>(root: P, config: &Config, drop_prefix: Option<P>) -> Self
    where
        P: AsRef<Path>,
    {
        Self::build_fielded(root, config, drop_prefix).index
    }

    pub fn build_fielded<P>(root: P, config: &Config, drop_prefix: Option<P>) -> IndexBuildResult
    where
        P: AsRef<Path>,
    {
        let corpus = FileSystemIndexCorpus::new(root, drop_prefix);
        Self::from_corpus_fielded(&corpus, config)
    }

    pub fn from_corpus_fielded<C>(corpus: &C, config: &Config) -> IndexBuildResult
    where
        C: IndexCorpus,
    {
        Self::with_mode(corpus, config, IndexMode::Fielded)
    }

    pub fn with_mode(
        corpus: &impl IndexCorpus,
        config: &Config,
        mode: IndexMode,
    ) -> IndexBuildResult {
        Self::with_terms(corpus, config, mode, None)
    }

    /// Index only the supplied logical paths, in order. Documents are read in
    /// bounded parallel batches. A failed read never yields a partial index.
    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.index.paths", skip_all, fields(files = paths.len())))]
    pub fn try_from_paths<E: Send>(
        paths: BTreeSet<PathBuf>,
        read: impl Fn(&Path) -> Result<String, E> + Sync,
        config: &Config,
        mode: IndexMode,
        selected: Option<&HashSet<&str>>,
    ) -> Result<Self, E> {
        let selected = selected.map(Selection::new);
        let mut documents = DocumentRegistry::new();
        let mut postings = HashMap::new();
        crate::corpus::try_ordered_map(
            paths.into_iter(),
            |path| {
                read(&path).map(|content| {
                    let doc = IndexCorpusDocument {
                        path,
                        file_size_bytes: content.len() as u64,
                        content,
                    };
                    ProcessedDocument::analyze(doc, config, mode, selected.as_ref())
                })
            },
            |row| {
                Self::insert_processed_document(&mut documents, &mut postings, row?);
                Ok::<_, E>(())
            },
        )?;
        Ok(Self::from_parts(postings, documents))
    }

    /// For a known fielded vocabulary, omit unrequested postings while
    /// preserving field lengths and absolute positions. Never use a projection
    /// for a full snapshot, corpus statistics, feedback or cosine norms.
    /// Plain mode always constructs the complete n-gram index.
    pub fn with_terms(
        corpus: &impl IndexCorpus,
        config: &Config,
        mode: IndexMode,
        selected: Option<&HashSet<&str>>,
    ) -> IndexBuildResult {
        let selected = selected.map(Selection::new);
        Self::build_with(corpus, |doc| {
            ProcessedDocument::analyze(doc, config, mode, selected.as_ref())
        })
    }

    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.index.build", level = "info", skip_all, fields(workers = rayon::current_num_threads())))]
    fn build_with(
        corpus: &impl IndexCorpus,
        analyze: impl Fn(IndexCorpusDocument) -> ProcessedDocument + Sync,
    ) -> IndexBuildResult {
        let mut documents = DocumentRegistry::new();
        let mut postings = HashMap::new();
        let report = corpus.process(analyze, |doc| {
            Self::insert_processed_document(&mut documents, &mut postings, doc);
        });
        #[cfg(feature = "tracing")]
        tracing::info!(
            files = report.indexed_document_count,
            skipped = report.skipped_document_count(),
            terms = postings.len(),
            "index ready"
        );
        IndexBuildResult {
            index: Self::from_parts(postings, documents),
            report,
        }
    }
}

impl<R> InvertedIndex<R>
where
    R: DocumentCatalog,
{
    #[cfg(test)]
    fn process_document<F>(
        entry_path: &Path,
        content: &str,
        transform_fn: &F,
    ) -> HashMap<Term, OwnedPostingList>
    where
        F: Fn(&str) -> HashMap<Term, u32> + Sync,
    {
        let document = ProcessedDocument::plain(
            IndexCorpusDocument {
                path: entry_path.to_path_buf(),
                content: content.to_string(),
                file_size_bytes: content.len() as u64,
            },
            transform_fn,
        );
        let mut registry = DocumentRegistry::new();
        let mut postings = HashMap::new();
        Self::insert_processed_document(&mut registry, &mut postings, document);
        postings
    }

    fn insert_processed_document(
        registry: &mut impl DocumentCatalog,
        postings: &mut HashMap<Term, OwnedPostingList>,
        document: ProcessedDocument,
    ) {
        let doc_id = registry.insert_or_update_with_features(document.metadata);
        match document.terms {
            DocumentTerms::Owned(rows) => {
                for (term, posting) in rows {
                    postings.entry(term).or_default().insert(doc_id, posting);
                }
            }
            DocumentTerms::Buffered(rows) => rows.for_each(|word, posting| {
                // Allocate a key only for the first document containing it.
                let list = match postings.get_mut(word) {
                    Some(list) => list,
                    None => postings.entry(Term(word.to_owned())).or_default(),
                };
                list.insert(doc_id, posting);
            }),
        }
    }

    pub fn get_postings(&self, term: &Term) -> Option<&OwnedPostingList> {
        self.postings.get(term)
    }

    /// Admit a previously unloaded term from the same snapshot. The catalog
    /// already includes every document and all field lengths.
    pub fn load_term(&mut self, term: Term, list: OwnedPostingList) -> bool {
        if list.is_empty() || list.keys().any(|id| self.documents.get(id).is_none()) {
            return false;
        }
        let std::collections::hash_map::Entry::Vacant(slot) = self.postings.entry(term) else {
            return false;
        };
        self.document_norms.take();
        if let Some(updates) = &mut self.updates {
            updates.load(slot.key(), &list);
        }
        slot.insert(list);
        true
    }

    pub fn postings_iter(&self) -> impl Iterator<Item = (&Term, &OwnedPostingList)> {
        self.postings.iter()
    }

    pub fn document_norm(&self, doc_id: DocId) -> Option<f64> {
        self.document_norms
            .get_or_init(|| Self::compute_document_norms(&self.postings, self.documents.len()))
            .get(&doc_id)
            .copied()
    }

    pub fn num_docs(&self) -> usize {
        self.documents.len()
    }

    pub fn avg_doc_length(&self) -> f64 {
        self.documents.avg_doc_length()
    }

    pub fn avg_field_length(&self, field: DocumentField) -> f64 {
        self.documents.avg_field_length(field)
    }

    pub fn corpus_stats(&self, high_frequency_limit: usize) -> CorpusStats {
        let mut term_summaries: Vec<TermFrequencySummary> = self
            .postings
            .iter()
            .map(|(term, documents)| TermFrequencySummary {
                term: term.0.clone(),
                collection_frequency: documents.values().map(|doc| doc.term_freq()).sum(),
                document_frequency: documents.len(),
            })
            .collect();

        let singleton_term_count = term_summaries
            .iter()
            .filter(|summary| summary.collection_frequency == 1)
            .count();

        term_summaries.sort_by(|left, right| {
            right
                .collection_frequency
                .cmp(&left.collection_frequency)
                .then_with(|| right.document_frequency.cmp(&left.document_frequency))
                .then_with(|| left.term.cmp(&right.term))
        });
        term_summaries.truncate(high_frequency_limit);

        CorpusStats {
            document_count: self.documents.len(),
            total_token_count: self.documents.total_token_length(),
            vocabulary_size: self.postings.len(),
            singleton_term_count,
            high_frequency_terms: term_summaries,
        }
    }

    pub fn total_token_count(&self) -> u64 {
        self.documents.total_token_length()
    }

    pub fn vocabulary_size(&self) -> usize {
        self.postings.len()
    }

    pub fn collection_frequency(&self, term: &Term) -> usize {
        self.postings.get(term).map_or(0, |documents| {
            documents.values().map(|doc| doc.term_freq()).sum()
        })
    }

    pub fn doc_id(&self, path: &Path) -> Option<DocId> {
        self.documents.doc_id(path)
    }

    #[inline]
    pub fn document(&self, id: DocId) -> Option<&DocumentMetadata> {
        self.documents.get(id)
    }

    pub fn documents(&self) -> impl Iterator<Item = &DocumentMetadata> {
        self.documents.iter()
    }

    pub fn doc_freq(&self, term: &Term) -> usize {
        self.postings
            .get(term)
            .map_or(0, |documents| documents.len())
    }

    /// Prepare for repeated sparse edits by mapping each document back to
    /// its terms. Costs one pass over the postings and additional memory
    /// proportional to their count and the vocabulary. Repeated calls reuse
    /// the table. It is derived in memory and omitted from snapshots.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "rr.index.prepare_updates", skip_all)
    )]
    pub fn prepare_updates(&mut self) {
        self.updates.get_or_insert_with(|| {
            Box::new(live::LiveRows::new(&self.postings, self.documents.len()))
        });
    }

    /// Release the reverse table while retaining all applied edits.
    pub fn clear_update_cache(&mut self) {
        self.updates = None;
    }

    fn insert_processed(&mut self, row: ProcessedDocument) {
        if let Some(updates) = &mut self.updates {
            let id = self.documents.insert_or_update_with_features(row.metadata);
            updates.replace(&mut self.postings, id, row.terms);
        } else {
            Self::insert_processed_document(&mut self.documents, &mut self.postings, row);
        }
    }

    pub fn update<F>(&mut self, path: &Path, transform_fn: &F)
    where
        F: Fn(&str) -> HashMap<Term, u32> + Sync,
    {
        self.update_path(path, |doc| ProcessedDocument::plain(doc, transform_fn));
    }

    pub fn update_fielded(&mut self, path: &Path, config: &Config) {
        self.update_path(path, |doc| {
            ProcessedDocument::analyze(doc, config, IndexMode::Fielded, None)
        });
    }

    fn update_path(
        &mut self,
        path: &Path,
        process: impl FnOnce(IndexCorpusDocument) -> ProcessedDocument,
    ) {
        let Ok(content) = crate::corpus::read_source(path) else {
            self.remove_document(path);
            return;
        };
        let row = process(IndexCorpusDocument {
            path: path.to_path_buf(),
            file_size_bytes: content.len() as u64,
            content,
        });
        self.document_norms.take();
        if self.updates.is_none()
            && let Some(id) = self.documents.doc_id(path)
        {
            self.remove_postings_for_doc(id);
        }
        self.insert_processed(row);
    }

    /// Apply a batch of already read files under their logical (root-relative)
    /// paths. Retire stale postings in one pass, retaining IDs on replacements.
    pub fn replace_batch(
        &mut self,
        removed: &[PathBuf],
        changed: Vec<IndexCorpusDocument>,
        config: &Config,
        mode: IndexMode,
    ) {
        self.apply_batch(removed, changed, config, mode);
    }

    fn apply_batch(
        &mut self,
        removed: &[PathBuf],
        mut changed: Vec<IndexCorpusDocument>,
        config: &Config,
        mode: IndexMode,
    ) -> HashSet<DocId> {
        let mut retired = HashSet::new();
        if removed.is_empty() && changed.is_empty() {
            return retired;
        }
        self.document_norms.take();
        for path in removed {
            if let Some(doc) = self.documents.remove(path) {
                if let Some(updates) = &mut self.updates {
                    updates.remove(&mut self.postings, doc.id);
                } else {
                    retired.insert(doc.id);
                }
            }
        }
        // Stable sorting followed by keeping the last value makes repeated
        // updates equivalent to processing the batch in arrival order.
        changed.sort_by(|a, b| a.path.cmp(&b.path));
        changed.dedup_by(|later, earlier| {
            if later.path == earlier.path {
                std::mem::swap(earlier, later);
                true
            } else {
                false
            }
        });
        if self.updates.is_none() {
            retired.extend(
                changed
                    .iter()
                    .filter_map(|doc| self.documents.doc_id(&doc.path)),
            );
        }
        if retired.len() == 1 {
            self.remove_postings_for_doc(*retired.iter().next().unwrap());
        } else if !retired.is_empty() {
            self.postings.retain(|_, list| {
                list.discard(&retired);
                !list.is_empty()
            });
        }
        crate::corpus::ordered_map(
            changed.into_iter(),
            |doc| ProcessedDocument::analyze(doc, config, mode, None),
            |doc| self.insert_processed(doc),
        );
        retired
    }

    /// Add partial candidates to an ephemeral index, preserving any complete
    /// documents already present. Each path has disjoint, ordered regions.
    /// A partial source has no syntax captures or reliable file header.
    pub fn add_regions(
        &mut self,
        sources: &BTreeMap<PathBuf, Vec<impl AsRef<str> + Sync>>,
        config: &Config,
        mode: IndexMode,
        selected: Option<&HashSet<&str>>,
    ) {
        let missing: Vec<_> = sources
            .iter()
            .filter(|(path, regions)| !regions.is_empty() && self.doc_id(path).is_none())
            .collect();
        if missing.is_empty() {
            return;
        }
        self.document_norms.take();
        let selected = selected.map(Selection::new);
        crate::corpus::ordered_map(
            missing.into_iter(),
            |(path, regions)| {
                ProcessedDocument::fragments(path, regions, config, mode, selected.as_ref())
            },
            |doc| self.insert_processed(doc),
        );
    }

    pub fn remove_document(&mut self, path: &Path) {
        if let Some(metadata) = self.documents.remove(path) {
            self.remove_postings_for_doc(metadata.id);
            self.document_norms.take();
        }
    }

    fn remove_postings_for_doc(&mut self, doc_id: DocId) {
        if let Some(updates) = &mut self.updates {
            updates.remove(&mut self.postings, doc_id);
            return;
        }
        self.postings.retain(|_, documents| {
            documents.remove(doc_id);
            !documents.is_empty()
        });
    }

    fn compute_document_norms(
        postings: &HashMap<Term, OwnedPostingList>,
        num_docs: usize,
    ) -> HashMap<DocId, f64> {
        // Summing in hash-table order creates process-dependent last bits
        // that can break a tie. Visit terms in the same order as the query.
        let mut ordered: Vec<_> = postings.iter().collect();
        ordered.sort_unstable_by_key(|&(term, _)| term);
        let mut dense = vec![None; num_docs];
        let mut squared_weights = HashMap::with_capacity(num_docs);
        for (_, doc_map) in ordered {
            let term_idf = idf(num_docs, doc_map.len());

            for (doc_id, term_doc) in doc_map {
                let tf = term_doc.term_freq() as f64;
                let weight = tf * term_idf;
                let sum = match dense.get_mut(doc_id.as_u32() as usize) {
                    Some(slot) => slot.get_or_insert(0.0),
                    None => squared_weights.entry(doc_id).or_insert(0.0),
                };
                *sum += weight * weight;
            }
        }

        for (id, value) in dense.into_iter().enumerate() {
            if let Some(sum) = value {
                squared_weights.insert(DocId::from_u32(id as u32), sum);
            }
        }
        for sum in squared_weights.values_mut() {
            *sum = sum.sqrt();
        }
        squared_weights
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::{HashMap, HashSet},
        path::{Path, PathBuf},
    };

    use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
    use repo_reaper_documents::DocumentRegistry;
    use repo_reaper_tokenizer::Config;
    use repo_reaper_types::{DocId, DocumentField, FileType, Term};
    use rust_stemmers::{Algorithm, Stemmer};

    use super::InvertedIndex;
    use crate::{IndexSkipReason, idf};

    mod live;

    type TestIndex = InvertedIndex<DocumentRegistry>;

    fn term_freqs(pairs: &[(&str, u32)]) -> HashMap<Term, u32> {
        pairs
            .iter()
            .map(|(s, c)| (Term(s.to_string()), *c))
            .collect()
    }

    fn get_term_doc<'a>(
        result: &'a HashMap<Term, crate::OwnedPostingList>,
        term: &str,
        doc_id: DocId,
    ) -> &'a super::TermDocument {
        result
            .get(&Term(term.to_string()))
            .unwrap()
            .get(&doc_id)
            .unwrap()
    }

    #[test]
    fn term_freq_matches_transform_frequency() {
        let transform_fn =
            |_: &str| -> HashMap<Term, u32> { term_freqs(&[("rust", 3), ("system", 1)]) };

        let result = TestIndex::process_document(Path::new("test.rs"), "", &transform_fn);
        let doc_id = result
            .get(&Term("rust".to_string()))
            .unwrap()
            .keys()
            .next()
            .unwrap();

        assert_eq!(get_term_doc(&result, "rust", doc_id).term_freq(), 3);
        assert_eq!(get_term_doc(&result, "system", doc_id).term_freq(), 1);
    }

    #[test]
    fn document_length_is_sum_of_all_frequencies() {
        let transform_fn =
            |_: &str| -> HashMap<Term, u32> { term_freqs(&[("rust", 3), ("system", 1)]) };

        let result = TestIndex::process_document(Path::new("test.rs"), "", &transform_fn);
        let doc_id = result
            .get(&Term("rust".to_string()))
            .unwrap()
            .keys()
            .next()
            .unwrap();

        assert_eq!(get_term_doc(&result, "rust", doc_id).length(), 4);
    }

    #[test]
    fn document_length_consistent_across_all_terms() {
        let transform_fn =
            |_: &str| -> HashMap<Term, u32> { term_freqs(&[("foo", 3), ("bar", 1), ("baz", 1)]) };

        let result = TestIndex::process_document(Path::new("test.rs"), "", &transform_fn);
        let doc_id = result
            .get(&Term("foo".to_string()))
            .unwrap()
            .keys()
            .next()
            .unwrap();

        let lengths: Vec<usize> = result
            .values()
            .filter_map(|docs| docs.get(&doc_id))
            .map(|td| td.length())
            .collect();

        assert!(lengths.iter().all(|&l| l == 5));
    }

    fn build_index(docs: &[(&str, &[(&str, u32)])]) -> InvertedIndex {
        InvertedIndex::from_documents(docs)
    }

    #[test]
    fn num_docs_returns_unique_document_count() {
        let index = build_index(&[
            ("a.rs", &[("foo", 2), ("bar", 1)]),
            ("b.rs", &[("bar", 1), ("baz", 3)]),
        ]);

        assert_eq!(index.num_docs(), 2);
    }

    #[test]
    fn num_docs_single_document_with_many_terms() {
        let index = build_index(&[("a.rs", &[("a", 1), ("b", 1), ("c", 1), ("d", 1)])]);

        assert_eq!(index.num_docs(), 1);
    }

    #[test]
    fn avg_doc_length_counts_each_document_once() {
        let index = build_index(&[
            ("a.rs", &[("foo", 2), ("bar", 1), ("baz", 2)]),
            ("b.rs", &[("bar", 1), ("qux", 2)]),
        ]);

        assert_eq!(index.avg_doc_length(), 4.0);
    }

    #[test]
    fn avg_doc_length_single_document() {
        let index = build_index(&[("a.rs", &[("x", 3), ("y", 7)])]);

        assert_eq!(index.avg_doc_length(), 10.0);
    }

    #[test]
    fn document_metadata_maps_id_back_to_path() {
        let index = build_index(&[("a.rs", &[("x", 3), ("y", 7)])]);

        let doc_id = index.doc_id(Path::new("a.rs")).unwrap();
        let metadata = index.document(doc_id).unwrap();

        assert_eq!(metadata.path, PathBuf::from("a.rs"));
        assert_eq!(metadata.token_length, 10);
    }

    #[test]
    fn document_norm_is_cached_by_document_id() {
        let index = build_index(&[
            ("a.rs", &[("rare", 1), ("common", 1)]),
            ("b.rs", &[("common", 1)]),
        ]);

        let doc_id = index.doc_id(Path::new("a.rs")).unwrap();
        let expected = (idf(2, 1).powi(2) + idf(2, 2).powi(2)).sqrt();

        assert!((index.document_norm(doc_id).unwrap() - expected).abs() < 1e-10);
    }

    #[test]
    fn cosine_norms_use_term_order_for_dense_and_sparse_ids() {
        let keys = [DocId::from_u32(0), DocId::from_u32(u32::MAX)];
        let rows = [("a", 1_000_000_000), ("b", 17), ("c", 122), ("d", 13)];
        let expected = rows
            .iter()
            .fold(0.0, |sum, &(_, count)| {
                let w = count as f64 * idf(2, 2);
                sum + w * w
            })
            .sqrt();
        for rotation in 0..rows.len() {
            let postings = rows
                .iter()
                .cycle()
                .skip(rotation)
                .take(rows.len())
                .map(|&(name, count)| {
                    let list =
                        keys.map(|id| (id, super::TermDocument::unfielded(1_000_000_152, count)));
                    (Term(name.into()), list.into_iter().collect())
                })
                .collect();
            let norms = TestIndex::compute_document_norms(&postings, 2);
            for id in keys {
                assert_eq!(norms[&id].to_bits(), expected.to_bits());
            }
        }
    }

    #[test]
    fn avg_doc_length_empty_index_is_zero() {
        let index = build_index(&[]);

        assert_eq!(index.avg_doc_length(), 0.0);
    }

    #[test]
    fn corpus_stats_reports_document_and_term_totals() {
        let index = build_index(&[
            ("a.rs", &[("shared", 2), ("only_a", 1)]),
            ("b.rs", &[("shared", 1), ("only_b", 4)]),
        ]);

        let stats = index.corpus_stats(10);

        assert_eq!(stats.document_count, 2);
        assert_eq!(stats.total_token_count, 8);
        assert_eq!(stats.vocabulary_size, 3);
        assert_eq!(stats.singleton_term_count, 1);
    }

    #[test]
    fn corpus_stats_reports_high_frequency_terms_in_stable_order() {
        let index = build_index(&[
            ("a.rs", &[("shared", 2), ("alpha", 3), ("zeta", 1)]),
            ("b.rs", &[("shared", 2), ("beta", 3)]),
        ]);

        let stats = index.corpus_stats(3);
        let terms: Vec<_> = stats
            .high_frequency_terms
            .iter()
            .map(|summary| {
                (
                    summary.term.as_str(),
                    summary.collection_frequency,
                    summary.document_frequency,
                )
            })
            .collect();

        assert_eq!(
            terms,
            vec![("shared", 4, 2), ("alpha", 3, 1), ("beta", 3, 1)]
        );
    }

    fn write_temp_file(dir: &std::path::Path, name: &str, content: &str) {
        let path = dir.join(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, content).unwrap();
    }

    fn identity_transform(content: &str) -> HashMap<Term, u32> {
        content
            .split_whitespace()
            .fold(HashMap::new(), |mut acc, word| {
                *acc.entry(Term(word.to_string())).or_insert(0) += 1;
                acc
            })
    }

    fn test_config() -> Config {
        Config {
            n_grams: 1,
            stemmer: Stemmer::create(Algorithm::English),
            stop_words: stop_words::get(stop_words::LANGUAGE::English)
                .par_iter()
                .map(|word| word.to_string())
                .collect::<HashSet<String>>(),
        }
    }

    #[test]
    fn new_with_drop_prefix_indexes_files_and_strips_paths() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(dir.path(), "src/main.rs", "hello world");
        write_temp_file(dir.path(), "src/lib.rs", "hello rust");

        let index = InvertedIndex::new(dir.path(), identity_transform, Some(dir.path()));

        assert_eq!(index.num_docs(), 2);

        let hello_docs = index.get_postings(&Term("hello".to_string())).unwrap();
        assert!(
            index
                .doc_id(Path::new("src/main.rs"))
                .is_some_and(|id| hello_docs.contains_key(&id))
        );
        assert!(
            index
                .doc_id(Path::new("src/lib.rs"))
                .is_some_and(|id| hello_docs.contains_key(&id))
        );
    }

    #[test]
    fn new_with_drop_prefix_stores_relative_paths_not_absolute() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(dir.path(), "a.txt", "token");

        let index = InvertedIndex::new(dir.path(), identity_transform, Some(dir.path()));

        let docs = index.get_postings(&Term("token".to_string())).unwrap();
        let paths: Vec<&PathBuf> = docs
            .keys()
            .filter_map(|doc_id| index.document(doc_id).map(|metadata| &metadata.path))
            .collect();

        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0], &PathBuf::from("a.txt"));
    }

    #[test]
    fn fielded_index_tracks_file_type_and_field_lengths() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(
            dir.path(),
            "src/inverted_index.rs",
            "fn parse2Json() { // running parser\nlet value = \"query-id\"; }",
        );

        let index = InvertedIndex::new_fielded(dir.path(), &test_config(), Some(dir.path()));
        let doc_id = index.doc_id(Path::new("src/inverted_index.rs")).unwrap();
        let metadata = index.document(doc_id).unwrap();

        assert_eq!(metadata.file_type, FileType::Rust);
        assert!(metadata.field_length(DocumentField::Content) > 0);
        assert!(metadata.field_length(DocumentField::Identifier) > 0);
        assert!(metadata.field_length(DocumentField::Comment) > 0);
        assert!(metadata.field_length(DocumentField::StringLiteral) > 0);
    }

    #[test]
    fn fielded_index_exposes_per_field_term_frequency() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(
            dir.path(),
            "src/inverted_index.rs",
            "fn unrelated() { let value = \"needle\"; }",
        );

        let index = InvertedIndex::new_fielded(dir.path(), &test_config(), Some(dir.path()));
        let doc_id = index.doc_id(Path::new("src/inverted_index.rs")).unwrap();
        let term_doc = index
            .get_postings(&Term("inverted_index".to_string()))
            .unwrap()
            .get(&doc_id)
            .unwrap();

        assert_eq!(term_doc.field_term_freq(DocumentField::FileName), 1);
        assert_eq!(term_doc.field_term_freq(DocumentField::RelativePath), 1);
        assert_eq!(term_doc.field_term_freq(DocumentField::Content), 0);
    }

    #[cfg(feature = "tree-sitter")]
    #[test]
    fn fielded_index_populates_rust_tree_sitter_symbol_fields() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(
            dir.path(),
            "src/bm25.rs",
            r#"
use crate::ranking::Score;

// ranking helper
pub struct BM25;
pub enum RankingMode { Fast }
pub trait Scorer { fn bm25_score(&self) -> Score; }
impl Scorer for BM25 {
    fn bm25_score(&self) -> Score {
        "symbol literal".into()
    }
}
"#,
        );

        let index = InvertedIndex::new_fielded(dir.path(), &test_config(), Some(dir.path()));
        let doc_id = index.doc_id(Path::new("src/bm25.rs")).unwrap();
        let bm25_docs = index.get_postings(&Term("bm25".to_string())).unwrap();
        let bm25_doc = bm25_docs.get(&doc_id).unwrap();
        let score_docs = index.get_postings(&Term("score".to_string())).unwrap();
        let score_doc = score_docs.get(&doc_id).unwrap();
        let metadata = index.document(doc_id).unwrap();

        assert!(bm25_doc.field_term_freq(DocumentField::Symbol) > 0);
        assert!(score_doc.field_term_freq(DocumentField::Symbol) > 0);
        assert!(metadata.field_length(DocumentField::Import) > 0);
        assert!(metadata.field_length(DocumentField::Comment) > 0);
        assert!(metadata.field_length(DocumentField::StringLiteral) > 0);
        assert!(
            metadata
                .field_spans
                .iter()
                .any(|span| span.field == DocumentField::Symbol && span.start_byte < span.end_byte)
        );
    }

    #[cfg(feature = "tree-sitter")]
    #[test]
    fn fielded_index_populates_supported_language_fields() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(
            dir.path(),
            "pkg/search.py",
            "import os\n# python comment\nclass Searcher:\n    def run_query(self):\n        return \"py literal\"\n",
        );
        write_temp_file(
            dir.path(),
            "pkg/search.ts",
            "import { thing } from './thing';\n// ts comment\ninterface Searcher { runQuery(): string }\nconst label = \"ts literal\";\n",
        );
        write_temp_file(
            dir.path(),
            "pkg/search.js",
            "import thing from './thing';\n// js comment\nclass Searcher { runQuery() { return \"js literal\"; } }\n",
        );
        write_temp_file(
            dir.path(),
            "pkg/search.go",
            "package pkg\nimport \"fmt\"\n// go comment\ntype Searcher struct {}\nfunc (s Searcher) RunQuery() string { return \"go literal\" }\n",
        );
        write_temp_file(
            dir.path(),
            "README.md",
            "---\ntitle: code search\n---\n# Search Guide\n\n```rust\nfn example() {}\n```\n",
        );
        write_temp_file(dir.path(), "config.toml", "name = \"fallback\"");

        let index = InvertedIndex::new_fielded(dir.path(), &test_config(), Some(dir.path()));

        for path in [
            "pkg/search.py",
            "pkg/search.ts",
            "pkg/search.js",
            "pkg/search.go",
        ] {
            let doc_id = index.doc_id(Path::new(path)).unwrap();
            let metadata = index.document(doc_id).unwrap();

            assert!(metadata.field_length(DocumentField::Symbol) > 0, "{path}");
            assert!(metadata.field_length(DocumentField::Import) > 0, "{path}");
            assert!(metadata.field_length(DocumentField::Comment) > 0, "{path}");
            assert!(
                metadata.field_length(DocumentField::StringLiteral) > 0,
                "{path}"
            );
        }

        let markdown_id = index.doc_id(Path::new("README.md")).unwrap();
        let markdown = index.document(markdown_id).unwrap();
        assert!(markdown.field_length(DocumentField::Symbol) > 0);
        assert!(markdown.field_length(DocumentField::Frontmatter) > 0);

        let toml_id = index.doc_id(Path::new("config.toml")).unwrap();
        let toml = index.document(toml_id).unwrap();
        assert_eq!(toml.field_length(DocumentField::Symbol), 0);
        assert!(toml.field_length(DocumentField::Content) > 0);
    }

    #[test]
    fn fielded_index_stores_positions_per_field_and_as_gaps() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(
            dir.path(),
            "src/metrics.rs",
            "// alpha beta gamma\nfn alpha_beta_gamma() {}",
        );

        let index = InvertedIndex::new_fielded(dir.path(), &test_config(), Some(dir.path()));
        let doc_id = index.doc_id(Path::new("src/metrics.rs")).unwrap();
        let alpha = index
            .get_postings(&Term("alpha".to_string()))
            .unwrap()
            .get(&doc_id)
            .unwrap();

        let content_positions = alpha
            .field_positions(DocumentField::Content)
            .unwrap()
            .positions();
        let comment_positions = alpha
            .field_positions(DocumentField::Comment)
            .unwrap()
            .positions();
        let identifier_positions = alpha
            .field_positions(DocumentField::Identifier)
            .unwrap()
            .positions();

        assert_ne!(content_positions, comment_positions);
        assert_eq!(comment_positions, vec![0]);
        assert_eq!(identifier_positions, vec![2]);
        assert_eq!(
            alpha
                .field_positions(DocumentField::Content)
                .unwrap()
                .gaps()
                .as_ref(),
            &[6]
        );
    }

    #[test]
    fn fielded_positions_are_document_local() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(dir.path(), "near.rs", "// alpha beta");
        write_temp_file(dir.path(), "far.rs", "// alpha gap beta");

        let index = InvertedIndex::new_fielded(dir.path(), &test_config(), Some(dir.path()));
        let near_doc = index.doc_id(Path::new("near.rs")).unwrap();
        let far_doc = index.doc_id(Path::new("far.rs")).unwrap();
        let alpha_docs = index.get_postings(&Term("alpha".to_string())).unwrap();

        assert_eq!(
            alpha_docs
                .get(&near_doc)
                .unwrap()
                .field_positions(DocumentField::Comment)
                .unwrap()
                .positions(),
            vec![0]
        );
        assert_eq!(
            alpha_docs
                .get(&far_doc)
                .unwrap()
                .field_positions(DocumentField::Comment)
                .unwrap()
                .positions(),
            vec![0]
        );
    }

    #[test]
    fn new_without_drop_prefix_uses_full_paths() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(dir.path(), "a.txt", "token");

        let index = InvertedIndex::new(dir.path(), identity_transform, None::<&std::path::Path>);

        let docs = index.get_postings(&Term("token".to_string())).unwrap();
        let doc_id = docs.keys().next().unwrap();
        let path = &index.document(doc_id).unwrap().path;

        assert!(path.is_absolute());
    }

    #[test]
    fn build_reports_indexed_and_skipped_documents() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(dir.path(), "valid.txt", "token");
        std::fs::write(dir.path().join("binary.bin"), [0xff, 0xfe]).unwrap();

        let result = InvertedIndex::build(dir.path(), identity_transform, Some(dir.path()));

        assert_eq!(result.index.num_docs(), 1);
        assert_eq!(result.report.indexed_document_count, 1);
        assert_eq!(result.report.skipped_document_count(), 1);
        assert_eq!(
            result.report.skipped_documents[0].path,
            dir.path().join("binary.bin")
        );
        assert!(matches!(
            result.report.skipped_documents[0].reason,
            IndexSkipReason::Read { .. }
        ));
    }

    #[test]
    fn update_removes_terms_that_no_longer_exist() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(dir.path(), "a.txt", "old shared");
        let path = dir.path().join("a.txt");
        let mut index = InvertedIndex::new(dir.path(), identity_transform, None::<&Path>);
        let original_doc_id = index.doc_id(&path).unwrap();

        write_temp_file(dir.path(), "a.txt", "new shared shared");
        index.update(&path, &identity_transform);
        let updated_doc_id = index.doc_id(&path).unwrap();

        assert!(index.get_postings(&Term("old".to_string())).is_none());

        let new_docs = index.get_postings(&Term("new".to_string())).unwrap();
        assert_eq!(updated_doc_id, original_doc_id);
        assert!(new_docs.contains_key(&updated_doc_id));

        let shared_docs = index.get_postings(&Term("shared".to_string())).unwrap();
        let shared = shared_docs.get(&updated_doc_id).unwrap();
        assert_eq!(shared.length(), 3);
        assert_eq!(shared.term_freq(), 2);
        assert_eq!(index.num_docs(), 1);
        assert_eq!(index.avg_doc_length(), 3.0);
    }

    #[test]
    fn update_recomputes_cached_document_norm_for_stable_doc_id() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(dir.path(), "a.txt", "rust rust code");
        let path = dir.path().join("a.txt");
        let mut index = InvertedIndex::new(dir.path(), identity_transform, None::<&Path>);
        let original_doc_id = index.doc_id(&path).unwrap();
        let original_norm = index.document_norm(original_doc_id).unwrap();

        write_temp_file(dir.path(), "a.txt", "rust");
        index.update(&path, &identity_transform);
        let updated_doc_id = index.doc_id(&path).unwrap();
        let expected = idf(1, 1);

        assert_eq!(updated_doc_id, original_doc_id);
        assert!((index.document_norm(updated_doc_id).unwrap() - expected).abs() < 1e-10);
        assert!(original_norm > expected);
    }

    #[test]
    fn update_missing_file_removes_existing_document() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(dir.path(), "a.txt", "token");
        let path = dir.path().join("a.txt");
        let mut index = InvertedIndex::new(dir.path(), identity_transform, None::<&Path>);
        let doc_id = index.doc_id(&path).unwrap();

        std::fs::remove_file(&path).unwrap();
        index.update(&path, &identity_transform);

        assert!(index.get_postings(&Term("token".to_string())).is_none());
        assert!(index.document_norm(doc_id).is_none());
        assert_eq!(index.num_docs(), 0);
        assert_eq!(index.avg_doc_length(), 0.0);
    }

    #[test]
    fn remove_document_removes_only_that_document() {
        let mut index = build_index(&[
            ("a.rs", &[("shared", 1), ("only_a", 1)]),
            ("b.rs", &[("shared", 2), ("only_b", 1)]),
        ]);
        let removed_doc_id = index.doc_id(Path::new("a.rs")).unwrap();

        index.remove_document(Path::new("a.rs"));

        assert!(index.get_postings(&Term("only_a".to_string())).is_none());

        let shared_docs = index.get_postings(&Term("shared".to_string())).unwrap();
        assert!(index.doc_id(Path::new("a.rs")).is_none());
        assert!(index.document_norm(removed_doc_id).is_none());
        assert!(
            index
                .doc_id(Path::new("b.rs"))
                .is_some_and(|id| shared_docs.contains_key(&id))
        );
        assert_eq!(index.num_docs(), 1);
        assert_eq!(index.avg_doc_length(), 3.0);
    }
}
