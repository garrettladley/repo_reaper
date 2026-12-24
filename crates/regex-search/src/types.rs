use std::{
    collections::BTreeSet,
    ops::{Range, RangeInclusive},
    path::{Path, PathBuf},
};

use repo_reaper_types::DocId;

use super::Trigram;

#[derive(Debug, thiserror::Error)]
pub enum RegexSearchError {
    #[error("could not write regex results")]
    Output(#[from] std::io::Error),
    #[error("invalid regex pattern")]
    InvalidPattern(#[source] regex::Error),
}

#[derive(Debug, thiserror::Error)]
pub enum RegexPostingsError {
    #[error("regex postings io failed")]
    Io(#[from] std::io::Error),
    #[error("invalid regex postings format")]
    InvalidFormat,
    #[error("regex postings file is too large")]
    FileTooLarge,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegexSearchMatch {
    pub path: PathBuf,
    pub byte_range: Range<usize>,
    pub line_range: RangeInclusive<usize>,
    pub matched_text: String,
}

/// A match that borrows the path and source for the duration of a visit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegexMatchRef<'a> {
    pub path: &'a Path,
    pub byte_range: Range<usize>,
    pub line_range: RangeInclusive<usize>,
    pub matched_text: &'a str,
}

impl RegexMatchRef<'_> {
    pub fn into_owned(self) -> RegexSearchMatch {
        RegexSearchMatch {
            path: self.path.to_owned(),
            byte_range: self.byte_range,
            line_range: self.line_range,
            matched_text: self.matched_text.to_owned(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegexSearchResult {
    pub candidate_count: usize,
    pub matches: Vec<RegexSearchMatch>,
}

pub type LiteralSearchResult = RegexSearchResult;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExperimentalSparseNgramComparison {
    /// Number of documents selected by the default trigram candidate path.
    pub classic_candidate_count: usize,
    /// Number of documents selected by the experimental sparse n-gram path.
    pub sparse_candidate_count: usize,
    /// Number of default trigram posting lists read for this literal.
    pub classic_posting_lookups: usize,
    /// Number of sparse n-gram posting lists read by the covering query.
    pub sparse_posting_lookups: usize,
    /// Number of distinct classic trigram keys in the current index.
    pub classic_index_key_count: usize,
    /// Number of distinct sparse n-gram keys in the current experimental index.
    pub sparse_index_key_count: usize,
    /// Number of classic trigram tokens emitted if this literal were indexed.
    pub classic_update_token_count: usize,
    /// Number of sparse n-gram tokens emitted if this literal were indexed.
    pub sparse_update_token_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegexCandidateSelection {
    pub candidates: BTreeSet<DocId>,
    pub diagnostics: RegexCandidateDiagnostics,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegexCandidateDiagnostics {
    pub full_corpus_count: usize,
    pub candidate_count: usize,
    pub selected_trigram_count: usize,
    pub selected_trigrams: Vec<Trigram>,
    pub fell_back_to_full_scan: bool,
}
