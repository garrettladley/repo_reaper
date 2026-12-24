//! Borrow lexical ranking hints or parse symbols, imports, comments and literals.

use repo_reaper_types::DocumentFeature;

mod lexical;
pub use lexical::Hints;

#[derive(Debug, Default, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CodeIntelligence {
    features: Vec<DocumentFeature>,
}

impl CodeIntelligence {
    pub fn new(features: Vec<DocumentFeature>) -> Self {
        Self { features }
    }

    pub fn features(&self) -> &[DocumentFeature] {
        &self.features
    }

    pub fn into_features(self) -> Vec<DocumentFeature> {
        self.features
    }
}

#[cfg(feature = "tree-sitter")]
pub use tree_sitter_impl::{CodeIntelligenceError, compile_language_query, extract};

#[cfg(not(feature = "tree-sitter"))]
#[derive(Debug, thiserror::Error)]
pub enum CodeIntelligenceError {
    #[error("tree-sitter support is not enabled")]
    Disabled,
}

#[cfg(not(feature = "tree-sitter"))]
pub fn extract(
    _file_type: repo_reaper_types::FileType,
    _path: &std::path::Path,
    _content: &str,
) -> Result<Option<CodeIntelligence>, CodeIntelligenceError> {
    Ok(None)
}

#[cfg(not(feature = "tree-sitter"))]
pub fn compile_language_query(
    _file_type: repo_reaper_types::FileType,
) -> Result<(), CodeIntelligenceError> {
    Err(CodeIntelligenceError::Disabled)
}

#[cfg(feature = "tree-sitter")]
mod tree_sitter_impl;
