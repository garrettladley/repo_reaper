//! Document registry, metadata, and quality signals.
//!
//! A [`DocumentRegistry`] maps each path to a stable identifier and its [`DocumentMetadata`], and
//! keeps the length averages used for ranking. [`StaticQualitySignals`] scores a file without
//! reference to any query.
//!
//! ```
//! use std::path::Path;
//!
//! use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
//!
//! let mut registry = DocumentRegistry::new();
//! registry.insert_or_update("src/lib.rs".into(), 12, 80);
//! registry.insert_or_update("vendor/a/util.rs".into(), 4, 30);
//!
//! let library = registry.get_by_path(Path::new("src/lib.rs")).unwrap();
//! let bundled = registry.get_by_path(Path::new("vendor/a/util.rs")).unwrap();
//! assert!(library.quality_signals.prior_score() > bundled.quality_signals.prior_score());
//! assert_eq!(registry.avg_doc_length(), 8.0);
//! ```

pub mod document_registry;
mod lengths;
pub mod quality;
mod rows;

pub use document_registry::{
    DocumentCatalog, DocumentMetadata, DocumentMetadataUpdate, DocumentRegistry, FieldSpan,
};
pub use lengths::FieldLengths;
pub use quality::{DocumentRole, StaticQualitySignals};
