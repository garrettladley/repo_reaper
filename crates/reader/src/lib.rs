//! What a ranker may ask of an index. Rankers depend on this interface
//! instead of the index, so the two compile and change independently.
//!
//! A ranker is generic over [`RankedIndexReader`]. It walks the posting list of
//! each query term and weighs the matches with collection statistics and [`idf`].
//!
//! # Examples
//!
//! ```
//! use std::path::{Path, PathBuf};
//!
//! use repo_reaper_postings::PostingList;
//! use repo_reaper_reader::{RankedIndexReader, idf};
//! # use std::{collections::HashMap, fs};
//! # use repo_reaper_index::InvertedIndex;
//! # use repo_reaper_types::Term;
//! # fn index(files: &[(&str, &str)]) -> std::io::Result<impl RankedIndexReader + use<>> {
//! #     let dir = tempfile::tempdir()?;
//! #     for (path, text) in files {
//! #         fs::write(dir.path().join(path), text)?;
//! #     }
//! #     let count_words = |text: &str| {
//! #         let mut counts = HashMap::new();
//! #         for word in text.split_whitespace() {
//! #             *counts.entry(Term(word.into())).or_insert(0) += 1;
//! #         }
//! #         counts
//! #     };
//! #     Ok(InvertedIndex::new(dir.path(), count_words, Some(dir.path())))
//! # }
//!
//! /// Ranks the documents containing `term` by TF-IDF, best first.
//! fn rank(index: &impl RankedIndexReader, term: &Term) -> Vec<(PathBuf, f64)> {
//!     let Some(postings) = index.postings(term) else {
//!         return Vec::new();
//!     };
//!     let weight = idf(index.num_docs(), postings.len());
//!     let mut hits: Vec<_> = postings
//!         .iter()
//!         .filter_map(|(id, entry)| {
//!             let path = index.document(id)?.path.clone();
//!             Some((path, entry.term_freq() as f64 * weight))
//!         })
//!         .collect();
//!     hits.sort_by(|a, b| b.1.total_cmp(&a.1));
//!     hits
//! }
//!
//! let index = index(&[("a.rs", "cache"), ("b.rs", "cache cache"), ("c.rs", "miss")])?;
//! let hits = rank(&index, &Term("cache".into()));
//! assert_eq!(hits.len(), 2);
//! assert_eq!(hits[0].0, Path::new("b.rs"));
//! assert_eq!(hits[0].1, 2.0 * hits[1].1);
//! # Ok::<(), std::io::Error>(())
//! ```

mod weighting;

use std::path::Path;

use repo_reaper_documents::DocumentMetadata;
use repo_reaper_postings::PostingList;
use repo_reaper_types::{DocId, DocumentField, Term};
pub use weighting::idf;

/// How to analyze documents independently of the requested vocabulary.
///
/// # Examples
///
/// The mode decides what is recorded for the same file:
///
/// ```
/// use std::path::Path;
///
/// use repo_reaper_index::InvertedIndex;
/// use repo_reaper_reader::IndexMode;
/// use repo_reaper_types::DocumentField;
/// # use repo_reaper_tokenizer::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
///
/// // Returns the comment length in tokens and the number of captures kept.
/// let analyze = |mode| {
///     let read = |_: &Path| Ok::<_, std::io::Error>("// cache miss\n".to_string());
///     let paths = ["a.rs".into()].into();
///     let index = InvertedIndex::try_from_paths(paths, read, &config, mode, None)?;
///     let doc = index.documents().next().unwrap();
///     Ok::<_, std::io::Error>((doc.field_length(DocumentField::Comment), doc.features.len()))
/// };
///
/// assert_eq!(analyze(IndexMode::Plain)?, (0, 0));
/// assert_eq!(analyze(IndexMode::Lexical)?, (2, 0));
/// assert_eq!(analyze(IndexMode::Ranked)?, (2, 0));
/// assert_eq!(analyze(IndexMode::Fielded)?, (2, 1));
/// # Ok::<(), std::io::Error>(())
/// ```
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

/// Read access to the postings, documents and statistics that ranking needs.
///
/// All methods must describe the same set of documents: the IDs in
/// [`postings`](Self::postings) resolve through [`document`](Self::document), and
/// [`doc_freq`](Self::doc_freq) is the length of the term's posting list.
///
/// The method examples below use a small in-memory index in which every
/// whitespace-separated word is a term.
///
/// # Examples
///
/// ```
/// use std::{collections::HashMap, fs};
///
/// use repo_reaper_index::InvertedIndex;
/// use repo_reaper_reader::RankedIndexReader;
/// use repo_reaper_types::Term;
///
/// /// The share of documents that contain `term`.
/// fn coverage(index: &impl RankedIndexReader, term: &str) -> f64 {
///     index.doc_freq(&Term(term.into())) as f64 / index.num_docs() as f64
/// }
///
/// let dir = tempfile::tempdir()?;
/// fs::write(dir.path().join("a.rs"), "cache miss")?;
/// fs::write(dir.path().join("b.rs"), "cache")?;
/// let count_words = |text: &str| {
///     let mut counts = HashMap::new();
///     for word in text.split_whitespace() {
///         *counts.entry(Term(word.into())).or_insert(0) += 1;
///     }
///     counts
/// };
/// let index = InvertedIndex::new(dir.path(), count_words, Some(dir.path()));
///
/// assert_eq!(coverage(&index, "cache"), 1.0);
/// assert_eq!(coverage(&index, "miss"), 0.5);
/// # Ok::<(), std::io::Error>(())
/// ```
pub trait RankedIndexReader {
    /// One term's posting list. It may borrow from the reader or own its
    /// entries, for example when they are decoded on demand.
    type Postings<'a>: PostingList + Sync
    where
        Self: 'a;

    /// Returns the documents containing `term`, or `None` if the index has no
    /// postings for it.
    ///
    /// The match is exact, so analyze the term the same way as the documents.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_postings::PostingList;
    /// use repo_reaper_reader::RankedIndexReader;
    /// # use std::{collections::HashMap, fs};
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_types::Term;
    /// # fn index(files: &[(&str, &str)]) -> std::io::Result<impl RankedIndexReader + use<>> {
    /// #     let dir = tempfile::tempdir()?;
    /// #     for (path, text) in files {
    /// #         fs::write(dir.path().join(path), text)?;
    /// #     }
    /// #     let count_words = |text: &str| {
    /// #         let mut counts = HashMap::new();
    /// #         for word in text.split_whitespace() {
    /// #             *counts.entry(Term(word.into())).or_insert(0) += 1;
    /// #         }
    /// #         counts
    /// #     };
    /// #     Ok(InvertedIndex::new(dir.path(), count_words, Some(dir.path())))
    /// # }
    ///
    /// let index = index(&[("a.rs", "cache cache miss"), ("b.rs", "miss")])?;
    ///
    /// let cache = index.postings(&Term("cache".into())).unwrap();
    /// let a = index.doc_id(Path::new("a.rs")).unwrap();
    /// assert_eq!(cache.len(), 1);
    /// assert_eq!(cache.get(a).unwrap().term_freq(), 2);
    /// assert!(index.postings(&Term("Cache".into())).is_none());
    /// # Ok::<(), std::io::Error>(())
    /// ```
    fn postings(&self, term: &Term) -> Option<Self::Postings<'_>>;

    /// Returns the metadata of every document, in no guaranteed order.
    ///
    /// This allocates one entry per document. Use [`document`](Self::document)
    /// to look up a single hit.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_reader::RankedIndexReader;
    /// # use std::{collections::HashMap, fs};
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_types::Term;
    /// # fn index(files: &[(&str, &str)]) -> std::io::Result<impl RankedIndexReader + use<>> {
    /// #     let dir = tempfile::tempdir()?;
    /// #     for (path, text) in files {
    /// #         fs::write(dir.path().join(path), text)?;
    /// #     }
    /// #     let count_words = |text: &str| {
    /// #         let mut counts = HashMap::new();
    /// #         for word in text.split_whitespace() {
    /// #             *counts.entry(Term(word.into())).or_insert(0) += 1;
    /// #         }
    /// #         counts
    /// #     };
    /// #     Ok(InvertedIndex::new(dir.path(), count_words, Some(dir.path())))
    /// # }
    ///
    /// let index = index(&[("a.rs", "cache"), ("b.rs", "miss")])?;
    ///
    /// let mut paths: Vec<_> = index.documents().iter().map(|doc| &doc.path).collect();
    /// paths.sort();
    /// assert_eq!(paths, ["a.rs", "b.rs"].map(Path::new));
    /// # Ok::<(), std::io::Error>(())
    /// ```
    fn documents(&self) -> Vec<&DocumentMetadata>;

    /// Returns the metadata for `id`, or `None` if no document has that ID.
    ///
    /// IDs come from posting lists or [`doc_id`](Self::doc_id). They can have
    /// gaps after deletions, so do not count from zero to visit all documents.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_types::DocId;
    /// use repo_reaper_reader::RankedIndexReader;
    /// # use std::{collections::HashMap, fs};
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_types::Term;
    /// # fn index(files: &[(&str, &str)]) -> std::io::Result<impl RankedIndexReader + use<>> {
    /// #     let dir = tempfile::tempdir()?;
    /// #     for (path, text) in files {
    /// #         fs::write(dir.path().join(path), text)?;
    /// #     }
    /// #     let count_words = |text: &str| {
    /// #         let mut counts = HashMap::new();
    /// #         for word in text.split_whitespace() {
    /// #             *counts.entry(Term(word.into())).or_insert(0) += 1;
    /// #         }
    /// #         counts
    /// #     };
    /// #     Ok(InvertedIndex::new(dir.path(), count_words, Some(dir.path())))
    /// # }
    ///
    /// let index = index(&[("a.rs", "cache cache miss")])?;
    ///
    /// let id = index.doc_id(Path::new("a.rs")).unwrap();
    /// let document = index.document(id).unwrap();
    /// assert_eq!(document.path, Path::new("a.rs"));
    /// assert_eq!(document.token_length, 3);
    /// assert!(index.document(DocId::from_u32(99)).is_none());
    /// # Ok::<(), std::io::Error>(())
    /// ```
    fn document(&self, id: DocId) -> Option<&DocumentMetadata>;

    /// Returns the ID of the document at `path`, or `None` if it is not indexed.
    ///
    /// `path` must equal the stored path, which is relative to the root when the
    /// index was built with that prefix dropped.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_reader::RankedIndexReader;
    /// # use std::{collections::HashMap, fs};
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_types::Term;
    /// # fn index(files: &[(&str, &str)]) -> std::io::Result<impl RankedIndexReader + use<>> {
    /// #     let dir = tempfile::tempdir()?;
    /// #     for (path, text) in files {
    /// #         fs::write(dir.path().join(path), text)?;
    /// #     }
    /// #     let count_words = |text: &str| {
    /// #         let mut counts = HashMap::new();
    /// #         for word in text.split_whitespace() {
    /// #             *counts.entry(Term(word.into())).or_insert(0) += 1;
    /// #         }
    /// #         counts
    /// #     };
    /// #     Ok(InvertedIndex::new(dir.path(), count_words, Some(dir.path())))
    /// # }
    ///
    /// let index = index(&[("a.rs", "cache")])?;
    ///
    /// let id = index.doc_id(Path::new("a.rs")).unwrap();
    /// assert_eq!(index.document(id).unwrap().path, Path::new("a.rs"));
    /// assert_eq!(index.doc_id(Path::new("missing.rs")), None);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    fn doc_id(&self, path: &Path) -> Option<DocId>;

    /// Returns the length of a document's TF-IDF vector, the divisor for cosine
    /// similarity.
    ///
    /// Each term contributes its raw frequency times [`idf`], and the norm is the
    /// square root of the summed squares. Returns `None` for an unknown document,
    /// one without terms, or a reader that does not provide norms. The in-memory
    /// index computes all norms on the first call after a change and caches them.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_reader::idf;
    /// use repo_reaper_reader::RankedIndexReader;
    /// # use std::{collections::HashMap, fs};
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_types::Term;
    /// # fn index(files: &[(&str, &str)]) -> std::io::Result<impl RankedIndexReader + use<>> {
    /// #     let dir = tempfile::tempdir()?;
    /// #     for (path, text) in files {
    /// #         fs::write(dir.path().join(path), text)?;
    /// #     }
    /// #     let count_words = |text: &str| {
    /// #         let mut counts = HashMap::new();
    /// #         for word in text.split_whitespace() {
    /// #             *counts.entry(Term(word.into())).or_insert(0) += 1;
    /// #         }
    /// #         counts
    /// #     };
    /// #     Ok(InvertedIndex::new(dir.path(), count_words, Some(dir.path())))
    /// # }
    ///
    /// let index = index(&[("a.rs", "cache miss"), ("b.rs", "cache")])?;
    ///
    /// // "miss" occurs in one of the two documents, "cache" in both.
    /// let a = index.doc_id(Path::new("a.rs")).unwrap();
    /// let expected = idf(2, 1).hypot(idf(2, 2));
    /// assert!((index.document_norm(a).unwrap() - expected).abs() < 1e-12);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    fn document_norm(&self, doc_id: DocId) -> Option<f64>;

    /// Returns the number of indexed documents, including those without terms.
    ///
    /// This is the `doc_count` to pass to [`idf`].
    ///
    /// # Examples
    ///
    /// ```
    /// use repo_reaper_reader::RankedIndexReader;
    /// # use std::{collections::HashMap, fs};
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_types::Term;
    /// # fn index(files: &[(&str, &str)]) -> std::io::Result<impl RankedIndexReader + use<>> {
    /// #     let dir = tempfile::tempdir()?;
    /// #     for (path, text) in files {
    /// #         fs::write(dir.path().join(path), text)?;
    /// #     }
    /// #     let count_words = |text: &str| {
    /// #         let mut counts = HashMap::new();
    /// #         for word in text.split_whitespace() {
    /// #             *counts.entry(Term(word.into())).or_insert(0) += 1;
    /// #         }
    /// #         counts
    /// #     };
    /// #     Ok(InvertedIndex::new(dir.path(), count_words, Some(dir.path())))
    /// # }
    ///
    /// let index = index(&[("a.rs", "cache"), ("empty.rs", "")])?;
    ///
    /// assert_eq!(index.num_docs(), 2);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    fn num_docs(&self) -> usize;

    /// Returns the mean document length in tokens, the length BM25 normalizes by.
    ///
    /// A fielded index sums the lengths of all fields, so a word that belongs to
    /// several fields counts once in each. The in-memory index returns `0.0` when
    /// it has no documents.
    ///
    /// # Examples
    ///
    /// ```
    /// use repo_reaper_reader::RankedIndexReader;
    /// # use std::{collections::HashMap, fs};
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_types::Term;
    /// # fn index(files: &[(&str, &str)]) -> std::io::Result<impl RankedIndexReader + use<>> {
    /// #     let dir = tempfile::tempdir()?;
    /// #     for (path, text) in files {
    /// #         fs::write(dir.path().join(path), text)?;
    /// #     }
    /// #     let count_words = |text: &str| {
    /// #         let mut counts = HashMap::new();
    /// #         for word in text.split_whitespace() {
    /// #             *counts.entry(Term(word.into())).or_insert(0) += 1;
    /// #         }
    /// #         counts
    /// #     };
    /// #     Ok(InvertedIndex::new(dir.path(), count_words, Some(dir.path())))
    /// # }
    ///
    /// let index = index(&[("a.rs", "cache cache miss"), ("b.rs", "cache")])?;
    ///
    /// // (3 + 1) tokens / 2 documents
    /// assert_eq!(index.avg_doc_length(), 2.0);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    fn avg_doc_length(&self) -> f64;

    /// Returns the mean length of `field` in tokens, over every document.
    ///
    /// Documents without the field count as zero, which lowers the mean. The
    /// result is `0.0` for an index built with [`IndexMode::Plain`].
    ///
    /// # Examples
    ///
    /// ```
    /// use repo_reaper_reader::RankedIndexReader;
    /// use repo_reaper_types::DocumentField;
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_reader::IndexMode;
    /// # use repo_reaper_tokenizer::Config;
    /// # use rust_stemmers::{Algorithm, Stemmer};
    /// # fn lexical_index(files: &[(&str, &str)]) -> std::io::Result<impl RankedIndexReader + use<>> {
    /// #     let config = Config {
    /// #         n_grams: 1,
    /// #         stemmer: Stemmer::create(Algorithm::English),
    /// #         stop_words: Default::default(),
    /// #     };
    /// #     let dir = tempfile::tempdir()?;
    /// #     for (path, text) in files {
    /// #         std::fs::write(dir.path().join(path), text)?;
    /// #     }
    /// #     InvertedIndex::try_from_paths(
    /// #         files.iter().map(|(path, _)| path.into()).collect(),
    /// #         |path| std::fs::read_to_string(dir.path().join(path)),
    /// #         &config,
    /// #         IndexMode::Lexical,
    /// #         None,
    /// #     )
    /// # }
    ///
    /// let index = lexical_index(&[("a.rs", "cache cache miss"), ("empty.rs", "")])?;
    ///
    /// // (3 + 0) content tokens / 2 documents
    /// assert_eq!(index.avg_field_length(DocumentField::Content), 1.5);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    fn avg_field_length(&self, field: DocumentField) -> f64;

    /// Returns how many documents contain `term`, or `0` if none do.
    ///
    /// Repeats within a document count once. This is the `doc_freq` to pass to
    /// [`idf`]. For the total number of occurrences, use
    /// [`collection_frequency`](Self::collection_frequency).
    ///
    /// # Examples
    ///
    /// ```
    /// use repo_reaper_reader::RankedIndexReader;
    /// # use std::{collections::HashMap, fs};
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_types::Term;
    /// # fn index(files: &[(&str, &str)]) -> std::io::Result<impl RankedIndexReader + use<>> {
    /// #     let dir = tempfile::tempdir()?;
    /// #     for (path, text) in files {
    /// #         fs::write(dir.path().join(path), text)?;
    /// #     }
    /// #     let count_words = |text: &str| {
    /// #         let mut counts = HashMap::new();
    /// #         for word in text.split_whitespace() {
    /// #             *counts.entry(Term(word.into())).or_insert(0) += 1;
    /// #         }
    /// #         counts
    /// #     };
    /// #     Ok(InvertedIndex::new(dir.path(), count_words, Some(dir.path())))
    /// # }
    ///
    /// let index = index(&[("a.rs", "cache cache miss"), ("b.rs", "cache")])?;
    ///
    /// assert_eq!(index.doc_freq(&Term("cache".into())), 2);
    /// assert_eq!(index.doc_freq(&Term("absent".into())), 0);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    fn doc_freq(&self, term: &Term) -> usize;

    /// Returns the summed length of all documents in tokens, repeats included.
    ///
    /// With [`collection_frequency`](Self::collection_frequency), this gives the
    /// probability of a term across the whole collection.
    ///
    /// # Examples
    ///
    /// ```
    /// use repo_reaper_reader::RankedIndexReader;
    /// # use std::{collections::HashMap, fs};
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_types::Term;
    /// # fn index(files: &[(&str, &str)]) -> std::io::Result<impl RankedIndexReader + use<>> {
    /// #     let dir = tempfile::tempdir()?;
    /// #     for (path, text) in files {
    /// #         fs::write(dir.path().join(path), text)?;
    /// #     }
    /// #     let count_words = |text: &str| {
    /// #         let mut counts = HashMap::new();
    /// #         for word in text.split_whitespace() {
    /// #             *counts.entry(Term(word.into())).or_insert(0) += 1;
    /// #         }
    /// #         counts
    /// #     };
    /// #     Ok(InvertedIndex::new(dir.path(), count_words, Some(dir.path())))
    /// # }
    ///
    /// let index = index(&[("a.rs", "cache cache miss"), ("b.rs", "cache")])?;
    ///
    /// assert_eq!(index.total_token_count(), 4);
    /// let cache = index.collection_frequency(&Term("cache".into()));
    /// assert_eq!(cache as f64 / index.total_token_count() as f64, 0.75);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    fn total_token_count(&self) -> u64;

    /// Returns the number of distinct terms that have postings.
    ///
    /// An index built for a selected set of terms counts only those it kept.
    ///
    /// # Examples
    ///
    /// ```
    /// use repo_reaper_reader::RankedIndexReader;
    /// # use std::{collections::HashMap, fs};
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_types::Term;
    /// # fn index(files: &[(&str, &str)]) -> std::io::Result<impl RankedIndexReader + use<>> {
    /// #     let dir = tempfile::tempdir()?;
    /// #     for (path, text) in files {
    /// #         fs::write(dir.path().join(path), text)?;
    /// #     }
    /// #     let count_words = |text: &str| {
    /// #         let mut counts = HashMap::new();
    /// #         for word in text.split_whitespace() {
    /// #             *counts.entry(Term(word.into())).or_insert(0) += 1;
    /// #         }
    /// #         counts
    /// #     };
    /// #     Ok(InvertedIndex::new(dir.path(), count_words, Some(dir.path())))
    /// # }
    ///
    /// let index = index(&[("a.rs", "cache cache miss"), ("b.rs", "cache")])?;
    ///
    /// assert_eq!(index.vocabulary_size(), 2);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    fn vocabulary_size(&self) -> usize;

    /// Returns how often `term` occurs across all documents, or `0` if it never
    /// does.
    ///
    /// The in-memory index sums the term's posting list on each call. For the
    /// number of documents instead, use [`doc_freq`](Self::doc_freq).
    ///
    /// # Examples
    ///
    /// ```
    /// use repo_reaper_reader::RankedIndexReader;
    /// # use std::{collections::HashMap, fs};
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_types::Term;
    /// # fn index(files: &[(&str, &str)]) -> std::io::Result<impl RankedIndexReader + use<>> {
    /// #     let dir = tempfile::tempdir()?;
    /// #     for (path, text) in files {
    /// #         fs::write(dir.path().join(path), text)?;
    /// #     }
    /// #     let count_words = |text: &str| {
    /// #         let mut counts = HashMap::new();
    /// #         for word in text.split_whitespace() {
    /// #             *counts.entry(Term(word.into())).or_insert(0) += 1;
    /// #         }
    /// #         counts
    /// #     };
    /// #     Ok(InvertedIndex::new(dir.path(), count_words, Some(dir.path())))
    /// # }
    ///
    /// let index = index(&[("a.rs", "cache cache miss"), ("b.rs", "cache")])?;
    ///
    /// assert_eq!(index.collection_frequency(&Term("cache".into())), 3);
    /// assert_eq!(index.collection_frequency(&Term("absent".into())), 0);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    fn collection_frequency(&self, term: &Term) -> usize;
}

/// A reader that can also enumerate its vocabulary for query expansion.
///
/// It is separate from [`RankedIndexReader`] because a reader that loads only
/// the queried terms has no vocabulary to offer.
///
/// # Examples
///
/// ```
/// use repo_reaper_postings::PostingList;
/// use repo_reaper_reader::FeedbackTermSource;
/// # use std::{collections::HashMap, fs};
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_types::Term;
/// # fn index(files: &[(&str, &str)]) -> std::io::Result<impl FeedbackTermSource + use<>> {
/// #     let dir = tempfile::tempdir()?;
/// #     for (path, text) in files {
/// #         fs::write(dir.path().join(path), text)?;
/// #     }
/// #     let count_words = |text: &str| {
/// #         let mut counts = HashMap::new();
/// #         for word in text.split_whitespace() {
/// #             *counts.entry(Term(word.into())).or_insert(0) += 1;
/// #         }
/// #         counts
/// #     };
/// #     Ok(InvertedIndex::new(dir.path(), count_words, Some(dir.path())))
/// # }
///
/// /// Counts the terms that share at least one document with `term`.
/// fn related_terms(index: &impl FeedbackTermSource, term: &Term) -> usize {
///     let Some(seed) = index.postings(term) else {
///         return 0;
///     };
///     let mut terms = index.feedback_terms();
///     terms.retain(|&other| {
///         let postings = index.postings(other).unwrap();
///         other != term && postings.iter().any(|(id, _)| seed.get(id).is_some())
///     });
///     terms.len()
/// }
///
/// let index = index(&[("a.rs", "cache miss evict"), ("b.rs", "parser")])?;
/// assert_eq!(related_terms(&index, &Term("cache".into())), 2);
/// # Ok::<(), std::io::Error>(())
/// ```
pub trait FeedbackTermSource: RankedIndexReader {
    /// Returns every term that has postings, once each and in no guaranteed order.
    ///
    /// Query expansion scans this whole list for terms that also occur in the top
    /// results. Sort the terms if the order can affect your output.
    ///
    /// # Examples
    ///
    /// ```
    /// use repo_reaper_reader::FeedbackTermSource;
    /// # use std::{collections::HashMap, fs};
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_types::Term;
    /// # fn index(files: &[(&str, &str)]) -> std::io::Result<impl FeedbackTermSource + use<>> {
    /// #     let dir = tempfile::tempdir()?;
    /// #     for (path, text) in files {
    /// #         fs::write(dir.path().join(path), text)?;
    /// #     }
    /// #     let count_words = |text: &str| {
    /// #         let mut counts = HashMap::new();
    /// #         for word in text.split_whitespace() {
    /// #             *counts.entry(Term(word.into())).or_insert(0) += 1;
    /// #         }
    /// #         counts
    /// #     };
    /// #     Ok(InvertedIndex::new(dir.path(), count_words, Some(dir.path())))
    /// # }
    ///
    /// let index = index(&[("a.rs", "cache cache miss"), ("b.rs", "cache")])?;
    ///
    /// let mut terms = index.feedback_terms();
    /// terms.sort();
    /// assert_eq!(terms, [&Term("cache".into()), &Term("miss".into())]);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    fn feedback_terms(&self) -> Vec<&Term>;
}
