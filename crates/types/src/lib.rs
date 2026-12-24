//! Types shared by the search crates.

mod doc_id;
mod feature;
mod field;
mod file_type;
mod term;

pub use doc_id::DocId;
pub use feature::{ByteSpan, DocumentFeature, DocumentFeatures};
pub use field::{AnalyzerField, DocumentField};
pub use file_type::FileType;
pub use term::Term;
