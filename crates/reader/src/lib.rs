//! What a ranker may ask of an index. Rankers depend on this interface
//! instead of the index, so the two compile and change independently.

mod weighting;

use std::path::Path;

use repo_reaper_documents::DocumentMetadata;
use repo_reaper_postings::PostingList;
use repo_reaper_types::{DocId, DocumentField, Term};
pub use weighting::idf;

/// How to analyze documents independently of the requested vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum IndexMode {
    /// Unfielded frequencies from the configured n-gram analyzer.
    Plain,
    /// Language-independent hints and lexical fields, without parsing.
    Lexical,
    /// Parsed fields and positions, without copies of syntax captures.
    Ranked,
    /// Also keep the captured text and source spans for programmatic inspection.
    Fielded,
}

pub trait RankedIndexReader {
    type Postings<'a>: PostingList + Sync
    where
        Self: 'a;

    fn postings(&self, term: &Term) -> Option<Self::Postings<'_>>;
    fn documents(&self) -> Vec<&DocumentMetadata>;
    fn document(&self, id: DocId) -> Option<&DocumentMetadata>;
    fn doc_id(&self, path: &Path) -> Option<DocId>;
    fn document_norm(&self, doc_id: DocId) -> Option<f64>;
    fn num_docs(&self) -> usize;
    fn avg_doc_length(&self) -> f64;
    fn avg_field_length(&self, field: DocumentField) -> f64;
    fn doc_freq(&self, term: &Term) -> usize;
    fn total_token_count(&self) -> u64;
    fn vocabulary_size(&self) -> usize;
    fn collection_frequency(&self, term: &Term) -> usize;
}

/// A reader that can also enumerate its vocabulary for query expansion.
pub trait FeedbackTermSource: RankedIndexReader {
    fn feedback_terms(&self) -> Vec<&Term>;
}
