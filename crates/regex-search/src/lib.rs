//! Regex search with trigram candidate filtering.
//!
//! [`RegexSearchEngine`] scans every file under a root and needs no setup.
//! [`RegexBatch`] also scans, but remembers a small filter per file so later
//! patterns can skip files. [`TrigramIndex`] reads the whole corpus up front,
//! then opens only the files that could match. All three run the real matcher
//! before reporting a hit, so filtering changes the cost and not the matches.
//!
//! Patterns use the syntax of the [`regex`] crate. Byte offsets are 0-based
//! and line numbers are 1-based.
//!
//! ```
//! use repo_reaper_regex_search::{RegexSearchEngine, TrigramIndex};
//!
//! # let dir = tempfile::tempdir()?;
//! std::fs::write(dir.path().join("a.rs"), "fn main() {\n    let answer = 42;\n}\n")?;
//! std::fs::write(dir.path().join("b.rs"), "fn helper() {}\n")?;
//!
//! let scanned = RegexSearchEngine::new(dir.path()).search(r"answer = \d+")?;
//! assert_eq!(scanned[0].matched_text, "answer = 42");
//! assert_eq!(scanned[0].line_range.start().get(), 2);
//! assert_eq!(scanned[0].line_range.end().get(), 2);
//!
//! let indexed = TrigramIndex::new(dir.path()).search_regex(r"answer = \d+")?;
//! assert_eq!(indexed.matches, scanned);
//! assert_eq!(indexed.candidate_count, 1); // b.rs was never opened
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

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
use repo_reaper_one_indexed::OneIndexed;
pub use repo_reaper_regex_plan::{Plan as RegexCandidatePlan, Trigram, plan_pattern};
use repo_reaper_text_kernel::advance_line;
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
    let mut line = OneIndexed::MIN;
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
