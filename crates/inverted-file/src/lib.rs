//! Frequency-only export with compressed postings and skip tables.

pub mod compression;
mod layout;
pub mod skips;

pub use layout::{
    InvertedFileError, InvertedFileLayout, LexiconEntry, materialize_compressed_postings,
};
