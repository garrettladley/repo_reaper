//! Compact term postings and the lists that order them by document.

mod document;
mod list;

pub use document::{TermBuilder, TermDocument};
pub use list::{BTreePostingIter, OwnedPostingIter, OwnedPostingList, PostingList};
