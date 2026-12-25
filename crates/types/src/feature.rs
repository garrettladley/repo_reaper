use crate::{DocumentField, FileType};

/// Half-open byte range into a source file.
///
/// Offsets are 0-based and count UTF-8 bytes, not characters. The type does not
/// check that `start <= end` or that either offset is a character boundary.
///
/// ```
/// use repo_reaper_types::ByteSpan;
///
/// let source = "fn score_bm25() {}";
/// let span = ByteSpan { start: 3, end: 13 };
/// assert_eq!(&source[span.start..span.end], "score_bm25");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ByteSpan {
    /// Offset of the first byte in the range.
    pub start: usize,
    /// Offset one past the last byte in the range.
    pub end: usize,
}

/// A piece of source text assigned to one search field, such as a function name
/// or a comment.
///
/// ```
/// use repo_reaper_types::{ByteSpan, DocumentFeature, DocumentField};
///
/// let source = "use std::fmt;";
/// let import = DocumentFeature {
///     field: DocumentField::Import,
///     text: source.to_string(),
///     span: Some(ByteSpan { start: 0, end: source.len() }),
/// };
/// let span = import.span.unwrap();
/// assert_eq!(import.text, source[span.start..span.end]);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DocumentFeature {
    /// Search field the text counts toward.
    pub field: DocumentField,
    /// Extracted text. Extractors may trim it, so it can be shorter than `span`.
    pub text: String,
    /// Where the text came from in the file, or `None` if the extractor did not
    /// track positions.
    pub span: Option<ByteSpan>,
}

/// The extracted features of one file, together with its type.
///
/// ```
/// use repo_reaper_types::{DocumentFeature, DocumentFeatures, DocumentField, FileType};
///
/// let document = DocumentFeatures::new(
///     FileType::Rust,
///     vec![DocumentFeature {
///         field: DocumentField::Symbol,
///         text: "score_bm25".to_string(),
///         span: None,
///     }],
/// );
/// assert_eq!(document.file_type, FileType::Rust);
/// assert_eq!(document.features()[0].text, "score_bm25");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DocumentFeatures {
    /// Type of the file the features came from.
    pub file_type: FileType,
    features: Vec<DocumentFeature>,
}

impl DocumentFeatures {
    /// Stores the features in the given order, without sorting, deduplicating or
    /// checking them against `file_type`.
    ///
    /// ```
    /// use repo_reaper_types::{DocumentFeatures, FileType};
    ///
    /// let empty = DocumentFeatures::new(FileType::Json, Vec::new());
    /// assert_eq!(empty.file_type, FileType::Json);
    /// assert_eq!(empty.features(), []);
    /// ```
    pub fn new(file_type: FileType, features: Vec<DocumentFeature>) -> Self {
        Self {
            file_type,
            features,
        }
    }

    /// Borrows the features in the order passed to [`DocumentFeatures::new`].
    ///
    /// ```
    /// use repo_reaper_types::{DocumentFeature, DocumentFeatures, DocumentField, FileType};
    ///
    /// let feature = |field, text: &str| DocumentFeature { field, text: text.to_string(), span: None };
    /// let document = DocumentFeatures::new(
    ///     FileType::Go,
    ///     vec![
    ///         feature(DocumentField::Symbol, "Serve"),
    ///         feature(DocumentField::Comment, "// Serve blocks."),
    ///     ],
    /// );
    /// let symbols: Vec<_> = document
    ///     .features()
    ///     .iter()
    ///     .filter(|feature| feature.field == DocumentField::Symbol)
    ///     .map(|feature| feature.text.as_str())
    ///     .collect();
    /// assert_eq!(symbols, ["Serve"]);
    /// ```
    pub fn features(&self) -> &[DocumentFeature] {
        &self.features
    }

    /// Returns the owned features in their original order and drops the file type.
    ///
    /// ```
    /// use repo_reaper_types::{DocumentFeature, DocumentFeatures, DocumentField, FileType};
    ///
    /// let comment = DocumentFeature {
    ///     field: DocumentField::Comment,
    ///     text: "# setup".to_string(),
    ///     span: None,
    /// };
    /// let document = DocumentFeatures::new(FileType::Shell, vec![comment.clone()]);
    /// assert_eq!(document.into_features(), [comment]);
    /// ```
    pub fn into_features(self) -> Vec<DocumentFeature> {
        self.features
    }
}

#[cfg(test)]
mod tests {
    use super::{ByteSpan, DocumentFeature, DocumentFeatures};
    use crate::{DocumentField, FileType};

    #[test]
    fn document_features_round_trip_through_json() {
        let features = DocumentFeatures::new(
            FileType::Rust,
            vec![DocumentFeature {
                field: DocumentField::Symbol,
                text: "score_bm25".to_string(),
                span: Some(ByteSpan { start: 3, end: 13 }),
            }],
        );

        let encoded = serde_json::to_string(&features).unwrap();
        let decoded: DocumentFeatures = serde_json::from_str(&encoded).unwrap();

        assert_eq!(decoded, features);
    }
}
