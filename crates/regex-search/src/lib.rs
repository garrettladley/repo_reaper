//! Regex search with trigram candidate filtering.

mod batch;
mod candidate_mask;
mod corpus;
mod disk_postings;
mod engine;
mod planner;
mod sparse_ngram;
mod streamed;
mod trigram_index;
mod types;

use std::{ops::Range, path::Path};

pub use batch::{RegexBatch, signature_admits};
pub use corpus::{CorpusDocument, FileSystemCorpus, RegexCorpus};
pub use disk_postings::MmapRegexPostings;
pub use engine::RegexSearchEngine;
pub use repo_reaper_regex_plan::{Plan as RegexCandidatePlan, Trigram, plan_pattern};
use repo_reaper_search_kernel::advance_line;
#[cfg(feature = "test-support")]
pub use streamed::{line_matches, literal_offsets};
pub use trigram_index::{TrigramIndex, trigrams};
pub use types::{
    ExperimentalSparseNgramComparison, LiteralSearchResult, RegexCandidateDiagnostics,
    RegexCandidateSelection, RegexMatchRef, RegexPostingsError, RegexSearchError, RegexSearchMatch,
    RegexSearchResult,
};

/// Regex and literal iterators both yield disjoint ranges in increasing order.
fn matches_from_ranges<'a>(
    path: &'a Path,
    content: &'a str,
    ranges: impl Iterator<Item = Range<usize>> + 'a,
) -> impl Iterator<Item = RegexMatchRef<'a>> + 'a {
    let mut previous = 0;
    let mut line = 1;
    ranges.map(move |byte_range| {
        let bytes = content.as_bytes();
        let first = advance_line(bytes, previous, byte_range.start, line);
        line = advance_line(bytes, byte_range.start, byte_range.end, first);
        previous = byte_range.end;
        RegexMatchRef {
            path,
            line_range: first..=line,
            matched_text: &content[byte_range.clone()],
            byte_range,
        }
    })
}

#[cfg(test)]
mod tests;
