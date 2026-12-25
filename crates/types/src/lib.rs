//! Types shared by the search crates.
//!
//! They carry data between the crates that read, index and rank files, and do no
//! I/O themselves.
//!
//! ```
//! use std::path::Path;
//!
//! use repo_reaper_types::{DocumentFeature, DocumentFeatures, DocumentField, FileType};
//!
//! let path = Path::new("src/bm25.rs");
//! let document = DocumentFeatures::new(
//!     FileType::detect(path),
//!     vec![DocumentFeature {
//!         field: DocumentField::Symbol,
//!         text: "score_bm25".to_string(),
//!         span: None,
//!     }],
//! );
//! assert_eq!(document.file_type, FileType::Rust);
//! assert_eq!(document.features()[0].field.as_str(), "symbols");
//! ```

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
