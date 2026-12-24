//! Regex search with trigram candidate filtering.

mod candidate_mask;
mod corpus;
mod disk_postings;
mod engine;
mod planner;
mod sparse_ngram;
mod trigram_index;
mod types;

use std::ops::{Range, RangeInclusive};

pub use corpus::{CorpusDocument, FileSystemCorpus, RegexCorpus};
pub use disk_postings::MmapRegexPostings;
pub use engine::RegexSearchEngine;
pub use repo_reaper_regex_plan::{Plan as RegexCandidatePlan, Trigram, plan_pattern};
pub use trigram_index::{TrigramIndex, trigrams};
pub use types::{
    ExperimentalSparseNgramComparison, LiteralSearchResult, RegexCandidateDiagnostics,
    RegexCandidateSelection, RegexPostingsError, RegexSearchError, RegexSearchMatch,
};

pub(crate) fn line_range_for_match(
    content: &str,
    byte_range: Range<usize>,
) -> RangeInclusive<usize> {
    let start_line = line_number_at_byte(content, byte_range.start);
    let end_line = if byte_range.is_empty() {
        start_line
    } else {
        line_number_at_byte(content, byte_range.end)
    };

    start_line..=end_line
}

fn line_number_at_byte(content: &str, byte_index: usize) -> usize {
    content.as_bytes()[..byte_index]
        .iter()
        .filter(|&&byte| byte == b'\n')
        .count()
        + 1
}

#[cfg(test)]
mod tests;
