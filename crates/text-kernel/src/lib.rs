//! Byte scanners for lines, words, literals and path records.
#![cfg_attr(verus_only, feature(proc_macro_hygiene))]

#[cfg(verus_only)]
use vstd::prelude::*;

#[cfg(not(verus_only))]
macro_rules! proof {
    ($($step:tt)*) => {};
}

mod delimiters;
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
