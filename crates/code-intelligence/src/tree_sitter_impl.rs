use std::{cell::Cell, path::Path, str::Utf8Error, sync::LazyLock};

use repo_reaper_types::{ByteSpan, DocumentFeature, DocumentField, FileType};
use tree_sitter::{Language, Parser, Query, QueryCursor, StreamingIterator};

use super::CodeIntelligence;

#[derive(Debug, thiserror::Error)]
pub enum CodeIntelligenceError {
    #[error("unsupported tree-sitter language: {0:?}")]
    UnsupportedLanguage(FileType),
    #[error("failed to configure tree-sitter parser for {file_type:?}: {source}")]
    ParserLanguage {
        file_type: FileType,
        source: tree_sitter::LanguageError,
    },
    #[error("failed to parse {file_type:?} source")]
    Parse { file_type: FileType },
    #[error("failed to compile {file_type:?} tree-sitter query: {message}")]
    Query {
        file_type: FileType,
        message: String,
    },
    #[error("tree-sitter captured invalid utf-8 for {file_type:?}: {source}")]
    CaptureText {
        file_type: FileType,
        source: Utf8Error,
    },
}

/// A grammar, its query, and the column for each capture are compiled together.
struct Grammar {
    language: Language,
    query: Query,
    fields: Box<[Option<DocumentField>]>,
}

impl Grammar {
    fn compile(language: Language, source: &str) -> Result<Self, String> {
        let query = Query::new(&language, source).map_err(|e| e.to_string())?;
        let fields = query
            .capture_names()
            .iter()
            .map(|name| field_for_capture(name))
            .collect();
        Ok(Self {
            language,
            query,
            fields,
        })
    }
}

fn grammar_for(
    file_type: FileType,
    path: &Path,
) -> Result<Option<&'static Grammar>, CodeIntelligenceError> {
    macro_rules! grammar {
        ($language:expr,$name:literal) => {{
            static ENTRY: LazyLock<Result<Grammar, String>> = LazyLock::new(|| {
                Grammar::compile(
                    $language.into(),
                    include_str!(concat!("queries/", $name, ".scm")),
                )
            });
            ENTRY.as_ref()
        }};
    }
    let entry = match file_type {
        FileType::Rust => grammar!(tree_sitter_rust::LANGUAGE, "rust"),
        FileType::Python => grammar!(tree_sitter_python::LANGUAGE, "python"),
        FileType::JavaScript => grammar!(tree_sitter_javascript::LANGUAGE, "javascript"),
        FileType::TypeScript
            if path.extension().is_some_and(|ext| {
                ext.eq_ignore_ascii_case("tsx") || ext.eq_ignore_ascii_case("jsx")
            }) =>
        {
            grammar!(tree_sitter_typescript::LANGUAGE_TSX, "typescript")
        }
        FileType::TypeScript => grammar!(tree_sitter_typescript::LANGUAGE_TYPESCRIPT, "typescript"),
        FileType::Go => grammar!(tree_sitter_go::LANGUAGE, "go"),
        FileType::Markdown => grammar!(tree_sitter_md_025::LANGUAGE, "markdown"),
        _ => return Ok(None),
    };
    entry
        .map(Some)
        .map_err(|message| CodeIntelligenceError::Query {
            file_type,
            message: message.clone(),
        })
}

#[derive(Default)]
struct Worker {
    parser: Parser,
    cursor: QueryCursor,
    active: Option<&'static Grammar>,
}

thread_local! {
    static WORKER: Cell<Option<Worker>> = const {Cell::new(None)};
}

#[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.syntax.parse", level = "debug", skip_all, fields(language = ?file_type, bytes = content.len())))]
pub fn extract(
    file_type: FileType,
    path: &Path,
    content: &str,
) -> Result<Option<CodeIntelligence>, CodeIntelligenceError> {
    let Some(grammar) = grammar_for(file_type, path)? else {
        return Ok(None);
    };
    let mut fields = WORKER.with(|slot| {
        // Taking the worker also allows reentrant extraction. A failed parse
        // discards the parser instead of resuming it on an unrelated file.
        let mut worker = slot.take().unwrap_or_default();
        let fields = worker.extract(file_type, grammar, content)?;
        slot.set(Some(worker));
        Ok::<_, CodeIntelligenceError>(fields)
    })?;

    if file_type == FileType::Markdown {
        fields.extend(markdown_frontmatter(content));
    }

    Ok(Some(CodeIntelligence::new(fields)))
}

pub fn compile_language_query(file_type: FileType) -> Result<(), CodeIntelligenceError> {
    grammar_for(file_type, Path::new(""))?;
    Ok(())
}

impl Worker {
    fn extract(
        &mut self,
        file_type: FileType,
        grammar: &'static Grammar,
        content: &str,
    ) -> Result<Vec<DocumentFeature>, CodeIntelligenceError> {
        if !self
            .active
            .is_some_and(|active| std::ptr::eq(active, grammar))
        {
            self.parser
                .set_language(&grammar.language)
                .map_err(|source| CodeIntelligenceError::ParserLanguage { file_type, source })?;
            self.active = Some(grammar);
        }
        let tree = self
            .parser
            .parse(content, None)
            .ok_or(CodeIntelligenceError::Parse { file_type })?;
        let source = content.as_bytes();
        let mut matches = self
            .cursor
            .matches(&grammar.query, tree.root_node(), source);
        let mut fields = Vec::new();

        while let Some(query_match) = matches.next() {
            for capture in query_match.captures {
                let Some(field) = grammar.fields[capture.index as usize] else {
                    continue;
                };
                let text = capture
                    .node
                    .utf8_text(source)
                    .map_err(|source| CodeIntelligenceError::CaptureText { file_type, source })?
                    .trim()
                    .to_string();
                if text.is_empty() {
                    continue;
                }
                fields.push(DocumentFeature {
                    field,
                    text,
                    span: Some(ByteSpan {
                        start: capture.node.start_byte(),
                        end: capture.node.end_byte(),
                    }),
                });
            }
        }

        Ok(fields)
    }
}

fn field_for_capture(name: &str) -> Option<DocumentField> {
    if name.starts_with("symbol.") {
        return Some(DocumentField::Symbol);
    }

    match name {
        "import" => Some(DocumentField::Import),
        "comment" => Some(DocumentField::Comment),
        "string" => Some(DocumentField::StringLiteral),
        "frontmatter" => Some(DocumentField::Frontmatter),
        _ => None,
    }
}

fn markdown_frontmatter(content: &str) -> Vec<DocumentFeature> {
    let Some(rest) = content.strip_prefix("---\n") else {
        return Vec::new();
    };
    let Some(end) = rest.find("\n---") else {
        return Vec::new();
    };
    let start = 4;
    let end_byte = start + end;
    let text = content[start..end_byte].trim().to_string();
    if text.is_empty() {
        return Vec::new();
    }

    vec![DocumentFeature {
        field: DocumentField::Frontmatter,
        text,
        span: Some(ByteSpan {
            start,
            end: end_byte,
        }),
    }]
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use repo_reaper_types::{DocumentField, FileType};

    use super::{compile_language_query, extract};

    fn texts_for(field: DocumentField, source: &[super::DocumentFeature]) -> Vec<&str> {
        source
            .iter()
            .filter(|extracted| extracted.field == field)
            .map(|extracted| extracted.text.as_str())
            .collect()
    }

    #[test]
    fn language_queries_compile() {
        for file_type in [
            FileType::Rust,
            FileType::Python,
            FileType::JavaScript,
            FileType::TypeScript,
            FileType::Go,
            FileType::Markdown,
        ] {
            compile_language_query(file_type).unwrap();
        }
    }

    #[test]
    fn rust_extraction_captures_core_code_fields() {
        let source = r#"
use std::collections::HashMap;

// score a document
pub struct SearchHit;
enum RankingAlgo { BM25 }
trait Scorer { fn score(&self); }
impl Scorer for SearchHit {
    fn score(&self) {
        let label = "BM25 score";
    }
}
"#;

        let extracted = extract(FileType::Rust, Path::new("lib.rs"), source)
            .unwrap()
            .unwrap();
        let fields = extracted.features();
        let symbols = texts_for(DocumentField::Symbol, fields);
        let imports = texts_for(DocumentField::Import, fields);
        let comments = texts_for(DocumentField::Comment, fields);
        let strings = texts_for(DocumentField::StringLiteral, fields);

        assert!(symbols.contains(&"SearchHit"));
        assert!(symbols.contains(&"RankingAlgo"));
        assert!(symbols.contains(&"Scorer"));
        assert!(symbols.contains(&"score"));
        assert!(imports.iter().any(|text| text.contains("HashMap")));
        assert!(
            comments
                .iter()
                .any(|text| text.contains("score a document"))
        );
        assert!(strings.iter().any(|text| text.contains("BM25 score")));
        assert!(fields.iter().all(|field| field.span.is_some()));
    }

    #[test]
    fn unsupported_languages_have_no_parser_fields() {
        assert!(
            extract(FileType::Toml, Path::new("Cargo.toml"), "[package]")
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn cached_grammars_distinguish_tsx_independently_of_extension_case() {
        use super::grammar_for;
        let grammar = |file: &str| {
            grammar_for(FileType::TypeScript, Path::new(file))
                .unwrap()
                .unwrap()
        };
        assert!(std::ptr::eq(grammar("x.tsx"), grammar("x.TSX")));
        assert!(!std::ptr::eq(grammar("x.ts"), grammar("x.TSX")));
        assert!(std::ptr::eq(grammar("x.ts"), grammar("other.ts")));
    }

    #[test]
    fn alternating_languages_and_malformed_inputs_match_fresh_workers() {
        use super::{Worker, grammar_for};
        let files = [
            ("empty.rs", ""),
            ("parse.rs", "fn x( { let s = \"α\";"),
            ("types.ts", "export interface Thing { run(): string; }"),
            ("view.TSX", "function Panel() { return <div>Ω</div> }"),
            ("view.jsx", "function Button() { return <button/> }"),
            (
                "main.go",
                "package control\nimport \"strings\"\nfunc RunTask() {}",
            ),
            ("app.py", "from abc import x\nclass Each: pass"),
            ("tiny.py", "# short"),
            ("readme.md", "# Name\n\nbody\n"),
            ("other.rs", "mod abc; fn active() {}"),
        ];
        for (name, content) in files.into_iter().cycle().take(50) {
            let path = Path::new(name);
            let kind = FileType::detect(path);
            let grammar = grammar_for(kind, path).unwrap().unwrap();
            let fresh = Worker::default().extract(kind, grammar, content).unwrap();
            let reused = extract(kind, path, content).unwrap().unwrap();
            assert_eq!(reused.features(), fresh.as_slice(), "{name}");
            for feature in reused.features() {
                let span = feature.span.unwrap();
                assert_eq!(feature.text, content[span.start..span.end].trim());
            }
        }
    }
}
