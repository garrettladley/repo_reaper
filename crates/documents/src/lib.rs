//! Document registry, metadata, and quality signals.

pub mod document_registry;
pub mod quality;

pub use document_registry::{
    DocumentCatalog, DocumentMetadata, DocumentMetadataUpdate, DocumentRegistry, FieldSpan,
};
pub use quality::{DocumentRole, StaticQualitySignals};
