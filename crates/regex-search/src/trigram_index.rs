use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
    sync::OnceLock,
};

use repo_reaper_documents::{DocumentCatalog, DocumentMetadata, DocumentRegistry};
use repo_reaper_regex_plan::plan_with_literal;
use repo_reaper_types::DocId;

use super::{
    ExperimentalSparseNgramComparison, FileSystemCorpus, LiteralSearchResult, MmapRegexPostings,
    RegexCandidatePlan, RegexCandidateSelection, RegexCorpus, RegexMatchRef, RegexPostingsError,
    RegexSearchError, RegexSearchMatch, RegexSearchResult, Trigram,
    candidate_mask::{self, Postings},
    matches_from_ranges, plan_pattern, planner,
    sparse_ngram::{SparseNgram, sparse_covering_ngrams, sparse_ngrams},
};

/// An in-memory index from trigrams to the documents containing them.
///
/// It stores no text. Searches use it to pick candidate documents, then read
/// those again from the corpus and run the real matcher. The index does not
/// notice edits, so call [`refresh_document`](TrigramIndex::refresh_document) or
/// [`remove_document`](TrigramIndex::remove_document) after a file changes. A
/// stale index can miss matches but never reports one that is not in the file.
///
/// The `experimental_*` candidate methods never drop a matching document either.
/// They differ in how many false candidates they keep.
///
/// ```
/// use repo_reaper_regex_search::TrigramIndex;
///
/// # let dir = tempfile::tempdir()?;
/// std::fs::write(dir.path().join("a.txt"), "cat")?;
/// std::fs::write(dir.path().join("b.txt"), "dog")?;
/// std::fs::write(dir.path().join("c.txt"), "cow")?;
/// let index = TrigramIndex::new(dir.path());
/// let result = index.search_regex("c(at|ow)")?;
///
/// assert_eq!(result.candidate_count, 2);
/// assert_eq!(result.matches[0].matched_text, "cat");
/// assert_eq!(result.matches[1].matched_text, "cow");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct TrigramIndex<C = FileSystemCorpus> {
    corpus: C,
    postings: Postings,
    sparse: OnceLock<SparseIndex>,
    documents: DocumentRegistry,
    doc_ids_by_path: Vec<DocId>,
}

impl TrigramIndex<FileSystemCorpus> {
    /// Reads and indexes every UTF-8 file under `root`, honoring gitignore rules.
    ///
    /// Unreadable files are skipped. Use [`with_corpus`](Self::with_corpus) with a
    /// [`FileSystemCorpus`] to change the gitignore setting.
    ///
    /// ```
    /// use repo_reaper_regex_search::TrigramIndex;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "one")?;
    /// std::fs::write(dir.path().join("b.txt"), "two")?;
    /// let index = TrigramIndex::new(dir.path());
    /// assert_eq!(index.num_docs(), 2);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn new(root: impl AsRef<Path>) -> Self {
        Self::with_corpus(FileSystemCorpus::new(root.as_ref()))
    }

    /// Stream verified matches in a fixed checkout without retaining the hit list.
    /// Refresh or rebuild the index after changing files.
    ///
    /// Emits in path order, then by position, and returns the count. An error from
    /// `emit` stops the search.
    ///
    /// ```
    /// use repo_reaper_regex_search::TrigramIndex;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "id=7 id=42")?;
    /// std::fs::write(dir.path().join("b.txt"), "none")?;
    /// let index = TrigramIndex::new(dir.path());
    /// let mut texts = Vec::new();
    /// let count = index.visit_borrowed(r"id=\d+", |hit| {
    ///     texts.push(hit.matched_text.to_owned());
    ///     Ok(())
    /// })?;
    /// assert_eq!(count, 2);
    /// assert_eq!(texts, ["id=7", "id=42"]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.regex.visit", skip_all, fields(bytes = pattern.len(), documents = self.num_docs())))]
    pub fn visit_borrowed(
        &self,
        pattern: &str,
        mut emit: impl FnMut(RegexMatchRef<'_>) -> std::io::Result<()>,
    ) -> Result<usize, RegexSearchError> {
        let regex = regex::Regex::new(pattern).map_err(RegexSearchError::InvalidPattern)?;
        let paths = self.ordered_paths(self.experimental_masked_candidates_for_regex(pattern));
        super::engine::visit_paths(paths.into_iter(), &regex, &mut emit).map_err(Into::into)
    }
}

impl<C> TrigramIndex<C>
where
    C: RegexCorpus,
{
    /// Indexes every document of `corpus`, which is kept to verify candidates.
    ///
    /// ```
    /// use repo_reaper_regex_search::{FileSystemCorpus, TrigramIndex};
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::create_dir(dir.path().join(".git"))?;
    /// std::fs::write(dir.path().join(".gitignore"), "*.log\n")?;
    /// std::fs::write(dir.path().join("a.log"), "needle")?;
    ///
    /// let corpus = FileSystemCorpus::new(dir.path()).with_respect_gitignore(false);
    /// let index = TrigramIndex::with_corpus(corpus);
    /// assert_eq!(index.search_literal("needle").matches.len(), 1);
    /// # Ok::<(), std::io::Error>(())
    /// ```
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

    /// Returns the documents containing `trigram`, or `None` if there are none.
    ///
    /// ```
    /// use repo_reaper_regex_search::{Trigram, TrigramIndex};
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "cats")?;
    /// std::fs::write(dir.path().join("b.txt"), "dogs")?;
    /// let index = TrigramIndex::new(dir.path());
    /// let cats = index.doc_id(&dir.path().join("a.txt")).unwrap();
    /// assert_eq!(index.postings(&Trigram(['c', 'a', 't'])), Some([cats].into()));
    /// assert_eq!(index.postings(&Trigram(['c', 'o', 'w'])), None);
    /// # Ok::<(), std::io::Error>(())
    /// ```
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

    /// Returns what the index recorded about a document, or `None` if the ID is not
    /// in use.
    ///
    /// `token_length` counts trigrams, repeats included. File type and field details
    /// are not filled in.
    ///
    /// ```
    /// use repo_reaper_regex_search::TrigramIndex;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "cats")?;
    /// let index = TrigramIndex::new(dir.path());
    /// let path = dir.path().join("a.txt");
    /// let document = index.document(index.doc_id(&path).unwrap()).unwrap();
    /// assert_eq!(document.path, path);
    /// assert_eq!(document.token_length, 2); // "cat" and "ats"
    /// assert_eq!(document.file_size_bytes, 4);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn document(&self, doc_id: DocId) -> Option<&DocumentMetadata> {
        self.documents.get(doc_id)
    }

    /// Returns the ID of an indexed path, which must be spelled as the corpus
    /// spelled it.
    ///
    /// ```
    /// use repo_reaper_regex_search::TrigramIndex;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "cat")?;
    /// let index = TrigramIndex::new(dir.path());
    /// let id = index.doc_id(&dir.path().join("a.txt")).unwrap();
    /// assert!(index.candidates_for_literal("cat").contains(&id));
    /// assert_eq!(index.doc_id("a.txt".as_ref()), None); // root is missing
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn doc_id(&self, path: &Path) -> Option<DocId> {
        self.documents.doc_id(path)
    }

    /// Returns how many documents are indexed, including ones too short to have a
    /// trigram.
    ///
    /// ```
    /// use repo_reaper_regex_search::TrigramIndex;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "cat")?;
    /// std::fs::write(dir.path().join("b.txt"), "x")?;
    /// let index = TrigramIndex::new(dir.path());
    /// assert_eq!(index.num_docs(), 2);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn num_docs(&self) -> usize {
        self.documents.len()
    }

    /// Reindexes one document after it was added, changed or deleted.
    ///
    /// Re-reads `path` from the corpus and drops it from the index if that fails.
    /// A refreshed document gets a new [`DocId`]. The path is not checked against
    /// the root or gitignore rules.
    ///
    /// ```
    /// use repo_reaper_regex_search::TrigramIndex;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "old")?;
    /// let mut index = TrigramIndex::new(dir.path());
    /// let path = dir.path().join("a.txt");
    /// std::fs::write(&path, "new")?;
    /// index.refresh_document(&path);
    ///
    /// assert_eq!(index.search_literal("new").matches.len(), 1);
    /// assert_eq!(index.search_literal("old").matches.len(), 0);
    /// assert_eq!(index.num_docs(), 1);
    /// # Ok::<(), std::io::Error>(())
    /// ```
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

    /// Drops one document from the index, returning whether it was there. The file
    /// itself is left alone.
    ///
    /// ```
    /// use repo_reaper_regex_search::TrigramIndex;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "needle")?;
    /// let mut index = TrigramIndex::new(dir.path());
    /// let path = dir.path().join("a.txt");
    /// assert!(index.remove_document(&path));
    /// assert!(!index.remove_document(&path));
    /// assert!(index.search_literal("needle").matches.is_empty());
    /// # Ok::<(), std::io::Error>(())
    /// ```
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

    /// Returns the documents that may contain `literal`, judged by its trigrams
    /// alone.
    ///
    /// Every document is returned when the literal has fewer than three characters or
    /// its trigrams are too common to help.
    ///
    /// ```
    /// use repo_reaper_regex_search::TrigramIndex;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "xxabcdefxx")?;
    /// std::fs::write(dir.path().join("b.txt"), "abc bcd cde def")?;
    /// std::fs::write(dir.path().join("c.txt"), "other")?;
    /// let index = TrigramIndex::new(dir.path());
    /// // b.txt has all the trigrams, but not next to each other.
    /// assert_eq!(index.candidates_for_literal("abcdef").len(), 2);
    /// assert_eq!(index.candidates_for_literal("ab").len(), 3);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn candidates_for_literal(&self, literal: &str) -> BTreeSet<DocId> {
        let query_trigrams = trigrams(literal);
        self.planned_candidates_for_regex_plan(&RegexCandidatePlan::And(query_trigrams))
            .candidates
    }

    /// Returns the documents that may match `pattern`, judged by trigrams alone.
    ///
    /// A pattern without usable trigrams, or one that does not parse, returns every
    /// document.
    ///
    /// ```
    /// use repo_reaper_regex_search::TrigramIndex;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "cat")?;
    /// std::fs::write(dir.path().join("b.txt"), "dog")?;
    /// std::fs::write(dir.path().join("c.txt"), "cow")?;
    /// let index = TrigramIndex::new(dir.path());
    /// let cat = index.doc_id(&dir.path().join("a.txt")).unwrap();
    /// assert_eq!(index.candidates_for_regex("cat+"), [cat].into());
    /// assert_eq!(index.candidates_for_regex(r"\w+").len(), 3);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn candidates_for_regex(&self, pattern: &str) -> BTreeSet<DocId> {
        self.candidates_for_regex_plan(&plan_pattern(pattern))
    }

    /// Returns the documents that may satisfy an existing plan.
    ///
    /// Use it to run one [`plan_pattern`] result against several indexes.
    ///
    /// ```
    /// use repo_reaper_regex_search::{TrigramIndex, plan_pattern};
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "cat")?;
    /// std::fs::write(dir.path().join("b.txt"), "dog")?;
    /// std::fs::write(dir.path().join("c.txt"), "cow")?;
    /// let index = TrigramIndex::new(dir.path());
    /// let plan = plan_pattern("cat|dog");
    /// let found = index.candidates_for_regex_plan(&plan);
    /// assert_eq!(found.len(), 2);
    /// assert_eq!(found, index.candidates_for_regex("cat|dog"));
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn candidates_for_regex_plan(&self, plan: &RegexCandidatePlan) -> BTreeSet<DocId> {
        self.planned_candidates_for_regex_plan(plan).candidates
    }

    /// Narrows [`candidates_for_regex`](Self::candidates_for_regex) using where
    /// trigrams occur.
    ///
    /// Takes one literal that every match must contain, usually the longest, and
    /// requires its trigrams to line up at consecutive positions, tracked modulo
    /// 16. Without such a literal of at least three characters, the plain
    /// candidates are returned.
    ///
    /// ```
    /// use repo_reaper_regex_search::TrigramIndex;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "xxabcdefxx")?;
    /// std::fs::write(dir.path().join("b.txt"), "abc bcd cde def")?;
    /// std::fs::write(dir.path().join("c.txt"), "other")?;
    /// let index = TrigramIndex::new(dir.path());
    /// assert_eq!(index.candidates_for_regex(".abcdef").len(), 2);
    /// assert_eq!(index.experimental_masked_candidates_for_regex(".abcdef").len(), 1);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn experimental_masked_candidates_for_regex(&self, pattern: &str) -> BTreeSet<DocId> {
        let (plan, literal) = plan_with_literal(pattern);
        let candidates = self.candidates_for_regex_plan(&plan);
        candidate_mask::filter(&self.postings, &literal, candidates)
    }

    /// Narrows [`candidates_for_literal`](Self::candidates_for_literal) by requiring
    /// the trigrams to line up at consecutive positions.
    ///
    /// Positions are tracked modulo 16, so false candidates are still possible.
    ///
    /// ```
    /// use repo_reaper_regex_search::TrigramIndex;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "xxabcdefxx")?;
    /// std::fs::write(dir.path().join("b.txt"), "abc bcd cde def")?;
    /// std::fs::write(dir.path().join("c.txt"), "other")?;
    /// let index = TrigramIndex::new(dir.path());
    /// let real = index.doc_id(&dir.path().join("a.txt")).unwrap();
    /// assert_eq!(index.candidates_for_literal("abcdef").len(), 2);
    /// let masked = index.experimental_masked_candidates_for_literal("abcdef");
    /// assert_eq!(masked, [real].into());
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn experimental_masked_candidates_for_literal(&self, literal: &str) -> BTreeSet<DocId> {
        let plain_candidates = self.candidates_for_literal(literal);
        candidate_mask::filter(&self.postings, literal, plain_candidates)
    }

    /// Returns the documents that may contain `literal`, using variable-length
    /// n-grams instead of trigrams.
    ///
    /// The first call reads the whole corpus again to build a second index, which
    /// later refreshes keep up to date. Documents that could not be read then are
    /// always candidates. A literal under two characters returns every document.
    ///
    /// ```
    /// use repo_reaper_regex_search::TrigramIndex;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.rs"), "let value = MAX_FILE_SIZE;")?;
    /// std::fs::write(dir.path().join("b.rs"), "MAX AX_ X_F _FI FIL ILE LE_ E_S _SI SIZ IZE")?;
    /// std::fs::write(dir.path().join("c.rs"), "other")?;
    /// let index = TrigramIndex::new(dir.path());
    /// let real = index.doc_id(&dir.path().join("a.rs")).unwrap();
    /// assert_eq!(index.candidates_for_literal("MAX_FILE_SIZE").len(), 2);
    /// let sparse = index.experimental_sparse_ngram_candidates_for_literal("MAX_FILE_SIZE");
    /// assert_eq!(sparse, [real].into());
    /// # Ok::<(), std::io::Error>(())
    /// ```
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

    /// Measures trigrams against sparse n-grams for one literal.
    ///
    /// Builds the sparse index on first use, like
    /// [`experimental_sparse_ngram_candidates_for_literal`](Self::experimental_sparse_ngram_candidates_for_literal).
    ///
    /// ```
    /// use repo_reaper_regex_search::TrigramIndex;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.rs"), "let value = MAX_FILE_SIZE;")?;
    /// std::fs::write(dir.path().join("b.rs"), "MAX AX_ X_F _FI FIL ILE LE_ E_S _SI SIZ IZE")?;
    /// std::fs::write(dir.path().join("c.rs"), "other")?;
    /// let index = TrigramIndex::new(dir.path());
    /// let costs = index.experimental_sparse_ngram_comparison_for_literal("MAX_FILE_SIZE");
    /// assert_eq!((costs.classic_candidate_count, costs.sparse_candidate_count), (2, 1));
    /// assert_eq!((costs.classic_posting_lookups, costs.sparse_posting_lookups), (11, 6));
    /// # Ok::<(), std::io::Error>(())
    /// ```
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

    /// Like [`candidates_for_regex`](Self::candidates_for_regex), with a report of
    /// how the planner decided.
    ///
    /// ```
    /// use repo_reaper_regex_search::TrigramIndex;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "cat")?;
    /// std::fs::write(dir.path().join("b.txt"), "dog")?;
    /// std::fs::write(dir.path().join("c.txt"), "cow")?;
    /// let index = TrigramIndex::new(dir.path());
    /// let selection = index.planned_candidates_for_regex("cat");
    /// assert_eq!(selection.candidates.len(), 1);
    /// assert_eq!(selection.diagnostics.selected_trigram_count, 1);
    /// assert!(!selection.diagnostics.fell_back_to_full_scan);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn planned_candidates_for_regex(&self, pattern: &str) -> RegexCandidateSelection {
        self.planned_candidates_for_regex_plan(&plan_pattern(pattern))
    }

    /// Like [`candidates_for_regex_plan`](Self::candidates_for_regex_plan), with a
    /// report of how the planner decided.
    ///
    /// Each trigram list starts from its rarest trigram and uses at most eight. It
    /// stops early once reading another posting list would cost more than checking
    /// the remaining documents.
    ///
    /// ```
    /// use repo_reaper_regex_search::{RegexCandidatePlan, TrigramIndex};
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "cat")?;
    /// std::fs::write(dir.path().join("b.txt"), "dog")?;
    /// std::fs::write(dir.path().join("c.txt"), "cow")?;
    /// let index = TrigramIndex::new(dir.path());
    /// let selection = index.planned_candidates_for_regex_plan(&RegexCandidatePlan::All);
    /// assert_eq!(selection.candidates.len(), 3);
    /// assert!(selection.diagnostics.fell_back_to_full_scan);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn planned_candidates_for_regex_plan(
        &self,
        plan: &RegexCandidatePlan,
    ) -> RegexCandidateSelection {
        planner::plan_candidates(plan, &self.postings, &self.doc_ids_by_path)
    }

    /// Saves the trigram postings to `directory` for [`MmapRegexPostings::open`].
    ///
    /// Paths and the position data used by the masked methods are not saved.
    ///
    /// ```
    /// use repo_reaper_regex_search::{MmapRegexPostings, Trigram, TrigramIndex};
    ///
    /// # let dir = tempfile::tempdir()?;
    /// # let store = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "cat")?;
    /// let index = TrigramIndex::new(dir.path());
    /// index.write_mmap_postings(store.path())?;
    ///
    /// let cat = Trigram(['c', 'a', 't']);
    /// let saved = MmapRegexPostings::open(store.path())?;
    /// assert_eq!(saved.postings(&cat)?, index.postings(&cat));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn write_mmap_postings(
        &self,
        directory: impl AsRef<Path>,
    ) -> Result<(), RegexPostingsError> {
        MmapRegexPostings::write_masked(directory, &self.postings)
    }

    /// Finds every non-overlapping occurrence of `literal`, taken as plain text.
    ///
    /// An empty literal finds nothing, unlike an empty regex.
    ///
    /// ```
    /// use repo_reaper_regex_search::TrigramIndex;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "a.b a+b")?;
    /// std::fs::write(dir.path().join("b.txt"), "axb")?;
    /// let index = TrigramIndex::new(dir.path());
    /// let result = index.search_literal("a.b");
    /// assert_eq!(result.matches.len(), 1); // "." is not a wildcard
    /// assert_eq!(result.matches[0].byte_range, 0..3);
    /// assert!(index.search_literal("").matches.is_empty());
    /// # Ok::<(), std::io::Error>(())
    /// ```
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

    /// Finds every match of `pattern`, in path order and then by position.
    ///
    /// Filter candidates using the plan and positional hints for a mandatory
    /// literal. Every retained document still goes through the matcher.
    ///
    /// ```
    /// use repo_reaper_regex_search::TrigramIndex;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "id=7\nid=42\n")?;
    /// std::fs::write(dir.path().join("b.txt"), "none")?;
    /// let index = TrigramIndex::new(dir.path());
    /// let result = index.search_regex(r"id=\d\d")?;
    /// assert_eq!(result.candidate_count, 1);
    /// assert_eq!(result.matches.len(), 1);
    /// assert_eq!(result.matches[0].line_range.start().get(), 2);
    /// assert_eq!(result.matches[0].line_range.end().get(), 2);
    /// assert_eq!(result.matches[0].matched_text, "id=42");
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.regex.indexed", level = "info", skip_all, fields(bytes = pattern.len(), documents = self.num_docs())))]
    pub fn search_regex(&self, pattern: &str) -> Result<RegexSearchResult, RegexSearchError> {
        let regex = regex::Regex::new(pattern).map_err(RegexSearchError::InvalidPattern)?;
        Ok(self.verify(
            self.experimental_masked_candidates_for_regex(pattern),
            |path, content, out| {
                let ranges = regex.find_iter(content).map(|m| m.range());
                out.extend(matches_from_ranges(path, content, ranges).map(|m| m.into_owned()));
            },
        ))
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

/// Returns every window of three consecutive characters, in text order.
///
/// Repeats are kept, and text under three characters gives an empty list. Windows
/// count Unicode scalar values, not bytes.
///
/// ```
/// use repo_reaper_regex_search::{Trigram, trigrams};
///
/// assert_eq!(trigrams("abcd"), [Trigram(['a', 'b', 'c']), Trigram(['b', 'c', 'd'])]);
/// assert_eq!(trigrams("λ🔬!"), [Trigram(['λ', '🔬', '!'])]);
/// assert!(trigrams("ab").is_empty());
/// ```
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
