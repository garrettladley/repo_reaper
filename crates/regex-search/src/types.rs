use std::{
    collections::BTreeSet,
    ops::{Range, RangeInclusive},
    path::{Path, PathBuf},
};

use repo_reaper_one_indexed::OneIndexed;
use repo_reaper_types::DocId;

use super::Trigram;

/// Why a search stopped.
///
/// Files that cannot be read are skipped and never cause an error.
///
/// ```
/// use repo_reaper_regex_search::{RegexSearchEngine, RegexSearchError};
///
/// # let dir = tempfile::tempdir()?;
/// let error = RegexSearchEngine::new(dir.path()).search("(").unwrap_err();
/// assert!(matches!(error, RegexSearchError::InvalidPattern(_)));
/// assert_eq!(error.to_string(), "invalid regex pattern");
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Debug, thiserror::Error)]
pub enum RegexSearchError {
    /// The caller's `emit` callback returned this error, or a large file could
    /// not be rewound for a second pass.
    #[error("could not write regex results")]
    Output(#[from] std::io::Error),
    /// The `regex` crate rejected the pattern. Nothing was searched.
    #[error("invalid regex pattern")]
    InvalidPattern(#[source] regex::Error),
}

/// Why on-disk postings could not be written, opened or read.
///
/// ```
/// use repo_reaper_regex_search::{MmapRegexPostings, RegexPostingsError};
///
/// # let dir = tempfile::tempdir()?;
/// let missing = MmapRegexPostings::open(dir.path()).unwrap_err();
/// assert!(matches!(missing, RegexPostingsError::Io(_)));
///
/// std::fs::write(dir.path().join("regex_lookup.bin"), "not an index")?;
/// std::fs::write(dir.path().join("regex_postings.bin"), "not an index")?;
/// let corrupt = MmapRegexPostings::open(dir.path()).unwrap_err();
/// assert!(matches!(corrupt, RegexPostingsError::InvalidFormat));
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Debug, thiserror::Error)]
pub enum RegexPostingsError {
    /// Creating, writing, opening or mapping a file failed.
    #[error("regex postings io failed")]
    Io(#[from] std::io::Error),
    /// A header, file length or posting offset does not fit the format.
    #[error("invalid regex postings format")]
    InvalidFormat,
    /// A stored count or offset overflows `usize` on this platform.
    #[error("regex postings file is too large")]
    FileTooLarge,
}

/// One verified match, owning its path and text.
///
/// ```
/// use repo_reaper_regex_search::RegexSearchEngine;
///
/// # let dir = tempfile::tempdir()?;
/// let path = dir.path().join("a.txt");
/// std::fs::write(&path, "one\ntwo\nthree\n")?;
/// let matches = RegexSearchEngine::new(dir.path()).search(r"two\nth")?;
///
/// assert_eq!(matches.len(), 1);
/// assert_eq!(matches[0].path, path);
/// assert_eq!(matches[0].byte_range, 4..10);
/// assert_eq!(matches[0].line_range.start().get(), 2);
/// assert_eq!(matches[0].line_range.end().get(), 3);
/// assert_eq!(matches[0].matched_text, "two\nth");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegexSearchMatch {
    /// The file as the walker or corpus named it, so it keeps the search root as
    /// a prefix.
    pub path: PathBuf,
    /// 0-based byte offsets into the file, end exclusive. Empty for an empty
    /// match.
    pub byte_range: Range<usize>,
    /// Lines from the start of the match to its end offset, inclusive.
    /// A match that ends with a line feed includes the line after it.
    pub line_range: RangeInclusive<OneIndexed>,
    /// The source text at `byte_range`.
    pub matched_text: String,
}

/// A match that borrows the path and source for the duration of a visit.
///
/// ```
/// use repo_reaper_regex_search::RegexSearchEngine;
///
/// # let dir = tempfile::tempdir()?;
/// std::fs::write(dir.path().join("a.txt"), "id=7\nid=42\n")?;
/// let mut rows = Vec::new();
/// RegexSearchEngine::new(dir.path()).visit_borrowed(r"id=\d+", |hit| {
///     rows.push(format!("{}:{}", hit.line_range.start(), hit.matched_text));
///     Ok(())
/// })?;
/// assert_eq!(rows, ["1:id=7", "2:id=42"]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegexMatchRef<'a> {
    /// The file as the walker or index named it.
    pub path: &'a Path,
    /// 0-based byte offsets into the file, end exclusive. Empty for an empty
    /// match.
    pub byte_range: Range<usize>,
    /// Lines from the start of the match to its end offset, inclusive.
    /// A match that ends with a line feed includes the line after it.
    pub line_range: RangeInclusive<OneIndexed>,
    /// The source text at `byte_range`.
    pub matched_text: &'a str,
}

impl RegexMatchRef<'_> {
    /// Copies the path and text so the match can outlive the visit.
    ///
    /// ```
    /// use std::path::Path;
    /// use repo_reaper_one_indexed::OneIndexed;
    /// use repo_reaper_regex_search::RegexMatchRef;
    ///
    /// let line = OneIndexed::new(2).unwrap();
    /// let hit = RegexMatchRef {
    ///     path: Path::new("a.txt"),
    ///     byte_range: 4..7,
    ///     line_range: line..=line,
    ///     matched_text: "two",
    /// };
    /// let owned = hit.into_owned();
    /// assert_eq!(owned.path, Path::new("a.txt"));
    /// assert_eq!(owned.byte_range, 4..7);
    /// assert_eq!(owned.line_range, line..=line);
    /// assert_eq!(owned.matched_text, "two");
    /// ```
    pub fn into_owned(self) -> RegexSearchMatch {
        RegexSearchMatch {
            path: self.path.to_owned(),
            byte_range: self.byte_range,
            line_range: self.line_range,
            matched_text: self.matched_text.to_owned(),
        }
    }
}

/// Verified matches from an indexed search, with the filtering cost.
///
/// ```
/// use repo_reaper_regex_search::TrigramIndex;
///
/// # let dir = tempfile::tempdir()?;
/// std::fs::write(dir.path().join("a.txt"), "cat cat")?;
/// std::fs::write(dir.path().join("b.txt"), "dog")?;
/// std::fs::write(dir.path().join("c.txt"), "cow")?;
/// let result = TrigramIndex::new(dir.path()).search_regex("cat")?;
///
/// assert_eq!(result.candidate_count, 1); // one file opened
/// assert_eq!(result.matches.len(), 2); // two hits inside it
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegexSearchResult {
    /// Documents that passed the filter and had to be checked. At least the
    /// number of documents with a match.
    pub candidate_count: usize,
    /// Matches in path order, then by position within the file.
    pub matches: Vec<RegexSearchMatch>,
}

/// Result of [`TrigramIndex::search_literal`](crate::TrigramIndex::search_literal).
pub type LiteralSearchResult = RegexSearchResult;

/// Query and index sizes for classic trigrams next to sparse n-grams.
///
/// Built by [`TrigramIndex::experimental_sparse_ngram_comparison_for_literal`](crate::TrigramIndex::experimental_sparse_ngram_comparison_for_literal).
///
/// ```
/// use repo_reaper_regex_search::TrigramIndex;
///
/// # let dir = tempfile::tempdir()?;
/// std::fs::write(dir.path().join("a.rs"), "MAX_FILE_SIZE")?;
/// let index = TrigramIndex::new(dir.path());
/// let costs = index.experimental_sparse_ngram_comparison_for_literal("MAX_FILE_SIZE");
///
/// assert_eq!(costs.classic_posting_lookups, 11); // 13 characters, 11 windows
/// assert!(costs.sparse_posting_lookups < costs.classic_posting_lookups);
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExperimentalSparseNgramComparison {
    /// Number of documents selected by the default trigram candidate path.
    pub classic_candidate_count: usize,
    /// Number of documents selected by the experimental sparse n-gram path.
    pub sparse_candidate_count: usize,
    /// Number of trigrams in the literal, repeats included. The planner may
    /// read fewer posting lists than this.
    pub classic_posting_lookups: usize,
    /// Number of sparse n-gram posting lists read by the covering query.
    pub sparse_posting_lookups: usize,
    /// Number of distinct classic trigram keys in the current index.
    pub classic_index_key_count: usize,
    /// Number of distinct sparse n-gram keys in the current experimental index.
    pub sparse_index_key_count: usize,
    /// Number of classic trigram tokens emitted if this literal were indexed,
    /// repeats included.
    pub classic_update_token_count: usize,
    /// Number of distinct sparse n-gram tokens emitted if this literal were
    /// indexed.
    pub sparse_update_token_count: usize,
}

/// Documents that may match, and how the planner chose them.
///
/// ```
/// use repo_reaper_regex_search::TrigramIndex;
///
/// # let dir = tempfile::tempdir()?;
/// for (name, text) in [("a", "cat"), ("b", "dog"), ("c", "cow")] {
///     std::fs::write(dir.path().join(name), text)?;
/// }
/// let index = TrigramIndex::new(dir.path());
/// let selection = index.planned_candidates_for_regex("cat");
///
/// let cat = index.doc_id(&dir.path().join("a")).unwrap();
/// assert_eq!(selection.candidates, [cat].into());
/// assert_eq!(selection.diagnostics.full_corpus_count, 3);
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegexCandidateSelection {
    /// A superset of the documents the pattern matches in.
    pub candidates: BTreeSet<DocId>,
    /// What the planner read to get there.
    pub diagnostics: RegexCandidateDiagnostics,
}

/// How a candidate set was planned.
///
/// ```
/// use repo_reaper_regex_search::{Trigram, TrigramIndex};
///
/// # let dir = tempfile::tempdir()?;
/// for (name, text) in [("a", "cat"), ("b", "dog"), ("c", "cow")] {
///     std::fs::write(dir.path().join(name), text)?;
/// }
/// let index = TrigramIndex::new(dir.path());
///
/// let narrow = index.planned_candidates_for_regex("cat").diagnostics;
/// assert_eq!(narrow.selected_trigrams, [Trigram(['c', 'a', 't'])]);
/// assert_eq!(narrow.candidate_count, 1);
///
/// let broad = index.planned_candidates_for_regex(r"\w+").diagnostics;
/// assert!(broad.fell_back_to_full_scan);
/// assert_eq!(broad.candidate_count, broad.full_corpus_count);
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegexCandidateDiagnostics {
    /// Documents the planner could choose from.
    pub full_corpus_count: usize,
    /// Documents selected. Never more than `full_corpus_count`.
    pub candidate_count: usize,
    /// Length of `selected_trigrams`.
    pub selected_trigram_count: usize,
    /// Trigrams looked up, in lookup order. A trigram shared by several branches
    /// of the plan can repeat. One that no document contains is listed too.
    pub selected_trigrams: Vec<Trigram>,
    /// Whether every document was selected because the plan had no usable trigram
    /// or reading its posting lists would not save work.
    pub fell_back_to_full_scan: bool,
}
