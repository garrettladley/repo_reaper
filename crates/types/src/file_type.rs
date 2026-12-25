use std::path::Path;

/// Language or format of a file, guessed from its path alone.
///
/// ```
/// use std::path::Path;
///
/// use repo_reaper_types::FileType;
///
/// assert_eq!(FileType::detect(Path::new("src/lib.rs")), FileType::Rust);
/// assert_eq!(FileType::detect(Path::new("src/main.zig")), FileType::UnknownText);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum FileType {
    /// `.rs`
    Rust,
    /// `.py`
    Python,
    /// `.js`, `.jsx`, `.mjs` and `.cjs`
    JavaScript,
    /// `.ts`, `.tsx`, `.mts` and `.cts`
    TypeScript,
    /// `.go`
    Go,
    /// `.md` and `.markdown`
    Markdown,
    /// `.toml`
    Toml,
    /// `.yaml` and `.yml`
    Yaml,
    /// `.json` and `.jsonc`
    Json,
    /// `.sh`, `.bash`, `.zsh`, `.fish`, and files named `Dockerfile`, `Makefile`,
    /// `Justfile` or `justfile`
    Shell,
    /// Anything else, including paths without an extension.
    UnknownText,
}

impl FileType {
    /// Returns the type for a path without reading the file.
    ///
    /// Extensions match in any ASCII case. The special names, such as `Dockerfile`,
    /// match only as written: `makefile` is `UnknownText`.
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_types::FileType;
    ///
    /// assert_eq!(FileType::detect(Path::new("docs/GUIDE.MD")), FileType::Markdown);
    /// assert_eq!(FileType::detect(Path::new("docker/Dockerfile")), FileType::Shell);
    /// assert_eq!(FileType::detect(Path::new("LICENSE")), FileType::UnknownText);
    /// ```
    pub fn detect(path: &Path) -> Self {
        if let Some(file_name) = path.file_name().and_then(|name| name.to_str()) {
            match file_name {
                "Cargo.toml" | "pyproject.toml" => return Self::Toml,
                "Dockerfile" | "Makefile" | "Justfile" | "justfile" => return Self::Shell,
                _ => {}
            }
        }

        let extension = path.extension().and_then(|s| s.to_str());
        let lower;
        let extension = match extension {
            Some(ext) if ext.bytes().any(|c| c.is_ascii_uppercase()) => {
                lower = ext.to_ascii_lowercase();
                Some(lower.as_str())
            }
            other => other,
        };
        match extension {
            Some("rs") => Self::Rust,
            Some("py") => Self::Python,
            Some("js" | "jsx" | "mjs" | "cjs") => Self::JavaScript,
            Some("ts" | "tsx" | "mts" | "cts") => Self::TypeScript,
            Some("go") => Self::Go,
            Some("md" | "markdown") => Self::Markdown,
            Some("toml") => Self::Toml,
            Some("yaml" | "yml") => Self::Yaml,
            Some("json" | "jsonc") => Self::Json,
            Some("sh" | "bash" | "zsh" | "fish") => Self::Shell,
            _ => Self::UnknownText,
        }
    }

    /// Returns whether the file's contents should be tokenized as prose.
    ///
    /// True for Markdown, and for `UnknownText` paths that have no extension or a
    /// known prose extension such as `.txt` or `.rst`. `path` matters only for
    /// `UnknownText`.
    ///
    /// Preserve exact identifiers for new language extensions. A grammar is
    /// optional and independent of the analyzer used for file contents.
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_types::FileType;
    ///
    /// let is_prose = |path: &str| {
    ///     let path = Path::new(path);
    ///     FileType::detect(path).is_prose(path)
    /// };
    /// assert!(is_prose("README.md"));
    /// assert!(is_prose("LICENSE"));
    /// assert!(!is_prose("src/main.zig"));
    /// ```
    pub fn is_prose(self, path: &Path) -> bool {
        match self {
            Self::Markdown => true,
            Self::UnknownText => path.extension().is_none_or(|ext| {
                ["txt", "text", "rst", "adoc", "asciidoc", "mdx", "org"]
                    .iter()
                    .any(|prose| ext.eq_ignore_ascii_case(prose))
            }),
            _ => false,
        }
    }
}
