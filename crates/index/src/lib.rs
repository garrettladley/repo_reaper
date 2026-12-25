//! Build, edit and query a fielded inverted index in memory.

mod fields;
mod inverted_index;
mod processed;
mod reader;

pub use inverted_index::{
    CorpusStats, IndexBuildResult, InvertedIndex, PostingOverlay, TermFrequencySummary,
};

/// Identifies which field extractor produced a persisted index.
pub const HAS_SYNTAX_PARSER: bool = cfg!(feature = "tree-sitter");
