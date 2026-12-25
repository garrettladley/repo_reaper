//! Borrow lexical ranking hints or parse symbols, imports, comments and literals.
//!
//! [`Hints`] is a line scanner that works on any text and borrows its results.
//! [`extract`] parses a file with its tree-sitter grammar and records byte spans.
//! It needs the `tree-sitter` feature, which is on by default. Without that
//! feature it returns `Ok(None)` for every file.
//!
//! ```
//! use std::path::Path;
//!
//! use repo_reaper_code_intelligence::{Hints, extract};
//! use repo_reaper_types::{DocumentField, FileType};
//!
//! let source = "fn main() {} // entry point";
//!
//! let hints = Hints::scan(source);
//! assert_eq!(hints.fragments(DocumentField::Symbol), ["main"]);
//! assert_eq!(hints.fragments(DocumentField::Comment), [" entry point"]);
//!
//! let parsed = extract(FileType::Rust, Path::new("main.rs"), source)?;
//! # #[cfg(not(feature = "tree-sitter"))]
//! # assert_eq!(parsed, None);
//! # #[cfg(feature = "tree-sitter")]
//! # {
//! let parsed = parsed.expect("Rust has a grammar");
//! assert_eq!(parsed.features()[0].text, "main");
//! assert_eq!(parsed.features()[1].text, "// entry point");
//! # }
//! # Ok::<(), repo_reaper_code_intelligence::CodeIntelligenceError>(())
//! ```

use repo_reaper_types::DocumentFeature;

mod lexical;
pub use lexical::{Hints, opens_char_literal};

/// The features found in one source file, in the order they were supplied.
///
/// Repeated features are kept. The default value holds none.
///
/// ```
/// use repo_reaper_code_intelligence::CodeIntelligence;
/// use repo_reaper_types::{ByteSpan, DocumentFeature, DocumentField};
///
/// let found = CodeIntelligence::new(vec![DocumentFeature {
///     field: DocumentField::Symbol,
///     text: "main".to_string(),
///     span: Some(ByteSpan { start: 3, end: 7 }),
/// }]);
///
/// assert_eq!(found.features()[0].text, "main");
/// assert!(CodeIntelligence::default().features().is_empty());
/// ```
#[derive(Debug, Default, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CodeIntelligence {
    features: Vec<DocumentFeature>,
}

impl CodeIntelligence {
    /// Wraps `features` without sorting, deduplicating or checking their spans.
    ///
    /// ```
    /// use repo_reaper_code_intelligence::CodeIntelligence;
    /// use repo_reaper_types::{DocumentFeature, DocumentField};
    ///
    /// let import = DocumentFeature {
    ///     field: DocumentField::Import,
    ///     text: "import os".to_string(),
    ///     span: None,
    /// };
    /// let found = CodeIntelligence::new(vec![import.clone(), import.clone()]);
    ///
    /// assert_eq!(found.features(), [import.clone(), import]);
    /// ```
    pub fn new(features: Vec<DocumentFeature>) -> Self {
        Self { features }
    }

    /// Borrows the features in their stored order.
    ///
    /// ```
    /// use repo_reaper_code_intelligence::CodeIntelligence;
    /// use repo_reaper_types::{DocumentFeature, DocumentField};
    ///
    /// let feature = |field, text: &str| DocumentFeature {
    ///     field,
    ///     text: text.to_string(),
    ///     span: None,
    /// };
    /// let found = CodeIntelligence::new(vec![
    ///     feature(DocumentField::Symbol, "Parser"),
    ///     feature(DocumentField::Comment, "# reads a file"),
    /// ]);
    ///
    /// let symbols: Vec<_> = found
    ///     .features()
    ///     .iter()
    ///     .filter(|feature| feature.field == DocumentField::Symbol)
    ///     .map(|feature| feature.text.as_str())
    ///     .collect();
    /// assert_eq!(symbols, ["Parser"]);
    /// ```
    pub fn features(&self) -> &[DocumentFeature] {
        &self.features
    }

    /// Takes the features in their stored order, without cloning their text.
    ///
    /// ```
    /// use repo_reaper_code_intelligence::CodeIntelligence;
    /// use repo_reaper_types::{DocumentFeature, DocumentField};
    ///
    /// let found = CodeIntelligence::new(vec![DocumentFeature {
    ///     field: DocumentField::StringLiteral,
    ///     text: "\"hello\"".to_string(),
    ///     span: None,
    /// }]);
    ///
    /// let texts: Vec<String> = found.into_features().into_iter().map(|f| f.text).collect();
    /// assert_eq!(texts, ["\"hello\""]);
    /// ```
    pub fn into_features(self) -> Vec<DocumentFeature> {
        self.features
    }
}

#[cfg(feature = "tree-sitter")]
pub use tree_sitter_impl::{CodeIntelligenceError, compile_language_query, extract};

/// Why parser support could not be used in a build without `tree-sitter`.
///
/// Enabling the feature replaces this type with one that has other variants.
///
/// ```
/// use repo_reaper_code_intelligence::CodeIntelligenceError;
///
/// assert_eq!(
///     CodeIntelligenceError::Disabled.to_string(),
///     "tree-sitter support is not enabled"
/// );
/// ```
#[cfg(not(feature = "tree-sitter"))]
#[derive(Debug, thiserror::Error)]
pub enum CodeIntelligenceError {
    /// The crate was built without the `tree-sitter` feature.
    #[error("tree-sitter support is not enabled")]
    Disabled,
}

/// Returns `Ok(None)` for every file, because this build has no parsers.
///
/// ```
/// use std::path::Path;
///
/// use repo_reaper_code_intelligence::extract;
/// use repo_reaper_types::FileType;
///
/// let parsed = extract(FileType::Rust, Path::new("main.rs"), "fn main() {}")?;
/// assert_eq!(parsed, None);
/// # Ok::<(), repo_reaper_code_intelligence::CodeIntelligenceError>(())
/// ```
#[cfg(not(feature = "tree-sitter"))]
pub fn extract(
    _file_type: repo_reaper_types::FileType,
    _path: &std::path::Path,
    _content: &str,
) -> Result<Option<CodeIntelligence>, CodeIntelligenceError> {
    Ok(None)
}

/// Returns [`CodeIntelligenceError::Disabled`] for every file type, because
/// this build has no queries.
///
/// ```
/// use repo_reaper_code_intelligence::{CodeIntelligenceError, compile_language_query};
/// use repo_reaper_types::FileType;
///
/// assert!(matches!(
///     compile_language_query(FileType::Rust),
///     Err(CodeIntelligenceError::Disabled)
/// ));
/// ```
#[cfg(not(feature = "tree-sitter"))]
pub fn compile_language_query(
    _file_type: repo_reaper_types::FileType,
) -> Result<(), CodeIntelligenceError> {
    Err(CodeIntelligenceError::Disabled)
}

#[cfg(feature = "tree-sitter")]
mod tree_sitter_impl;
