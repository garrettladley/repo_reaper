use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum FileType {
    Rust,
    Python,
    JavaScript,
    TypeScript,
    Go,
    Markdown,
    Toml,
    Yaml,
    Json,
    Shell,
    UnknownText,
}

impl FileType {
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

    /// Preserve exact identifiers for new language extensions. A grammar is
    /// optional and independent of the analyzer used for file contents.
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
