//! Frequency-only export with compressed postings and skip tables.
//!
//! [`InvertedFileLayout`] writes an index to disk and reads term frequencies back.
//! [`materialize_compressed_postings`] produces the same encoding in memory.
//!
//! ```
//! # use std::collections::HashMap;
//! # use repo_reaper_index::InvertedIndex;
//! # use repo_reaper_types::Term;
//! # fn word_counts(text: &str) -> HashMap<Term, u32> {
//! #     let mut counts = HashMap::new();
//! #     for word in text.split_whitespace() {
//! #         *counts.entry(Term(word.to_string())).or_default() += 1;
//! #     }
//! #     counts
//! # }
//! use repo_reaper_inverted_file::InvertedFileLayout;
//!
//! let source = tempfile::tempdir()?;
//! std::fs::write(source.path().join("a.rs"), "rust rust search")?;
//! std::fs::write(source.path().join("b.rs"), "rust")?;
//! let index = InvertedIndex::new(source.path(), word_counts, Some(source.path()));
//!
//! let export = tempfile::tempdir()?;
//! InvertedFileLayout::write(&index, export.path())?;
//!
//! let layout = InvertedFileLayout::open(export.path())?;
//! assert_eq!(layout.lexicon_len(), 2);
//! assert_eq!(layout.lexicon_entry("rust").unwrap().collection_frequency, 3);
//! assert_eq!(layout.postings_for("search")?.unwrap().len(), 1);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod compression;
mod layout;
pub mod skips;

pub use layout::{
    InvertedFileError, InvertedFileLayout, LexiconEntry, materialize_compressed_postings,
};
