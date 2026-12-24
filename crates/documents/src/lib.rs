//! Document registry, metadata, and quality signals.

pub mod document_registry;
mod lengths;
pub mod quality;
mod rows;

pub use document_registry::{
    DocumentCatalog, DocumentMetadata, DocumentMetadataUpdate, DocumentRegistry, FieldSpan,
};
pub use lengths::FieldLengths;
pub use quality::{DocumentRole, StaticQualitySignals};
