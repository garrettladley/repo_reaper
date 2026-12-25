//! Compact term postings and the lists that order them by document.
//!
//! A [`TermDocument`] holds one term's counts and positions in one document. A [`PostingList`] holds
//! that term's postings for every document that contains it. Analysis fills a [`TermBuilder`] per term,
//! and an [`OwnedPostingList`] collects the results.
//!
//! ```
//! use repo_reaper_postings::{OwnedPostingList, TermBuilder};
//! use repo_reaper_types::{DocId, DocumentField};
//!
//! // The term is the third token of a 10-token file.
//! let mut builder = TermBuilder::default();
//! builder.record(DocumentField::Content, 2);
//! let mut lengths = [0; DocumentField::ALL.len()];
//! lengths[DocumentField::Content as usize] = 10;
//!
//! let id = DocId::from_u32(7);
//! let mut list = OwnedPostingList::default();
//! list.insert(id, builder.finish(10, &lengths));
//!
//! let posting = list.get(&id).unwrap();
//! assert_eq!(posting.term_freq(), 1);
//! assert!(posting.in_opening_content());
//! ```

mod document;
mod list;

pub use document::{TermBuilder, TermDocument};
pub use list::{BTreePostingIter, OwnedPostingIter, OwnedPostingList, PostingList};
