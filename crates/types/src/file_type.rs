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

        match path.extension().and_then(|extension| extension.to_str()) {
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
}
