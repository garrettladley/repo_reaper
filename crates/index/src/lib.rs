//! Fielded inverted index and its on-disk formats.

pub mod compression;
pub mod corpus;
pub mod event_log;
mod fields;
pub mod inverted_file;
pub mod inverted_index;
mod posting;
mod processed;
pub mod reader;
pub mod skips;
pub mod snapshot;
mod weighting;

pub use corpus::{
    FileSystemIndexCorpus, IndexCorpus, IndexCorpusDocument, IndexCorpusScan, IndexSkipReason,
    SkippedDocument,
};
pub use event_log::IndexEvent;
pub use inverted_index::{
    CorpusStats, IndexBuildReport, IndexBuildResult, IndexMode, InvertedIndex, PositionList,
    PostingOverlay, TermDocument, TermFrequencySummary,
};
pub use reader::{OwnedPostingList, PostingList, RankedIndexReader};
pub use repo_reaper_search_kernel::PositionSlice;
pub use weighting::idf;

/// Identifies which field extractor produced a persisted index.
pub const HAS_SYNTAX_PARSER: bool = cfg!(feature = "tree-sitter");
