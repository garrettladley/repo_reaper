use std::fmt;

/// Part of a document that is indexed and weighted separately in ranking.
///
/// The same source text can count toward several fields. A function name, for
/// example, appears in both `Content` and `Symbol`.
///
/// `Display` writes the [`as_str`](Self::as_str) label. Serde uses the variant
/// name instead.
///
/// ```
/// use repo_reaper_types::DocumentField;
///
/// assert_eq!(DocumentField::Symbol.to_string(), "symbols");
/// assert_eq!(serde_json::to_string(&DocumentField::Symbol)?, r#""Symbol""#);
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum DocumentField {
    /// Last path component, including its extension.
    FileName,
    /// Whole document path, including the file name.
    RelativePath,
    /// File extension without the leading dot.
    Extension,
    /// Full text of the file, or the parts of it that were read.
    Content,
    /// Compound identifiers in the content, such as `score_bm25`, and their parts.
    Identifier,
    /// Names of declared functions and types, and Markdown headings.
    Symbol,
    /// Import statements, such as Rust `use` declarations.
    Import,
    /// Comment text.
    Comment,
    /// String literals, and fenced code blocks in Markdown.
    StringLiteral,
    /// Metadata between `---` lines at the start of a Markdown file.
    Frontmatter,
}

impl DocumentField {
    /// Every field, in declaration order.
    ///
    /// `ALL[field as usize] == field`, so arrays of per-field data can be indexed by
    /// `field as usize`. Encoded postings store these positions as field IDs.
    pub const ALL: [Self; 10] = [
        Self::FileName,
        Self::RelativePath,
        Self::Extension,
        Self::Content,
        Self::Identifier,
        Self::Symbol,
        Self::Import,
        Self::Comment,
        Self::StringLiteral,
        Self::Frontmatter,
    ];

    /// Returns a stable lowercase label, unique to each field.
    ///
    /// Labels do not always match the variant name: `RelativePath` is `path`, and
    /// several are plural.
    ///
    /// ```
    /// use repo_reaper_types::DocumentField;
    ///
    /// assert_eq!(DocumentField::RelativePath.as_str(), "path");
    /// assert_eq!(DocumentField::StringLiteral.as_str(), "string_literals");
    /// ```
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FileName => "filename",
            Self::RelativePath => "path",
            Self::Extension => "extension",
            Self::Content => "content",
            Self::Identifier => "identifiers",
            Self::Symbol => "symbols",
            Self::Import => "imports",
            Self::Comment => "comments",
            Self::StringLiteral => "string_literals",
            Self::Frontmatter => "frontmatter",
        }
    }

    /// Returns the [`AnalyzerField`] of the same name, which selects how the field's
    /// text is tokenized.
    ///
    /// ```
    /// use repo_reaper_types::{AnalyzerField, DocumentField};
    ///
    /// assert_eq!(DocumentField::Comment.analyzer_field(), AnalyzerField::Comment);
    /// ```
    pub fn analyzer_field(self) -> AnalyzerField {
        match self {
            Self::FileName => AnalyzerField::FileName,
            Self::RelativePath => AnalyzerField::RelativePath,
            Self::Extension => AnalyzerField::Extension,
            Self::Content => AnalyzerField::Content,
            Self::Identifier => AnalyzerField::Identifier,
            Self::Symbol => AnalyzerField::Symbol,
            Self::Import => AnalyzerField::Import,
            Self::Comment => AnalyzerField::Comment,
            Self::StringLiteral => AnalyzerField::StringLiteral,
            Self::Frontmatter => AnalyzerField::Frontmatter,
        }
    }
}

impl fmt::Display for DocumentField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Kind of text handed to an analyzer, used to choose between code and prose
/// tokenization.
///
/// Has one variant for each [`DocumentField`]. Queries have no document field but
/// are analyzed as `Content`.
///
/// ```
/// use repo_reaper_types::{AnalyzerField, DocumentField};
///
/// let fields = DocumentField::ALL.map(DocumentField::analyzer_field);
/// assert_eq!(fields[0], AnalyzerField::FileName);
/// assert_eq!(fields[9], AnalyzerField::Frontmatter);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AnalyzerField {
    /// Text from [`DocumentField::FileName`].
    FileName,
    /// Text from [`DocumentField::RelativePath`].
    RelativePath,
    /// Text from [`DocumentField::Extension`].
    Extension,
    /// Text from [`DocumentField::Content`].
    Content,
    /// Text from [`DocumentField::Identifier`].
    Identifier,
    /// Text from [`DocumentField::Symbol`].
    Symbol,
    /// Text from [`DocumentField::Import`].
    Import,
    /// Text from [`DocumentField::Comment`].
    Comment,
    /// Text from [`DocumentField::StringLiteral`].
    StringLiteral,
    /// Text from [`DocumentField::Frontmatter`].
    Frontmatter,
}
