//! Byte scanners for lines, words, literals and path records.
//!
//! Every function is pure and allocates nothing. Offsets are zero-based byte
//! positions and line numbers are one-based unless a function says otherwise.
//! Verus checks the implementations. Where a function states a requirement on
//! its arguments, the result is unspecified, and may be a panic, if it is not met.
//!
//! ```
//! use repo_reaper_one_indexed::OneIndexed;
//! use repo_reaper_text_kernel::{advance_line, line_body_end, next_delimiter};
//!
//! let source = b"x = 1\n# note\n";
//! let comment = next_delimiter(source, 0);
//! assert_eq!(comment, 6);
//! assert_eq!(advance_line(source, 0, comment, OneIndexed::MIN).get(), 2);
//!
//! let (end, next) = line_body_end(source, comment, 12);
//! assert_eq!(&source[comment..end], b"# note");
//! assert_eq!(next, source.len());
//! ```
#![cfg_attr(verus_only, feature(proc_macro_hygiene))]

#[cfg(verus_only)]
use vstd::prelude::*;

#[cfg(not(verus_only))]
macro_rules! proof {
    ($($step:tt)*) => {};
}

mod delimiters;
// Verus runs without Cargo, so include the same OneIndexed implementation by path.
#[cfg(verus_only)]
#[path = "../../one-indexed/src/index.rs"]
mod index;
mod lines;
mod literal;
mod marker;
mod quote;
mod record;
mod segment;
mod word;

pub use delimiters::{keyword_end, next_delimiter};
pub use lines::{
    adjacent_lines, advance_line, checked_line_range, covered_bytes, line_body_end, line_in_block,
    line_prefix, newline_block,
};
pub use literal::literal_frontier;
pub use marker::{dotted_version, header_marker};
pub use quote::closing_quote;
pub use record::path_size;
pub use segment::{component_end, join_shortens, may_split, unicode_flags};
pub use word::{word_ends, word_lanes};
