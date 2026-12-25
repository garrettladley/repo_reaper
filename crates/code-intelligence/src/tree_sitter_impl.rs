use std::{cell::Cell, path::Path, str::Utf8Error, sync::LazyLock};

use repo_reaper_types::{ByteSpan, DocumentFeature, DocumentField, FileType};
use tree_sitter::{Language, Parser, Query, QueryCursor, StreamingIterator};

use super::CodeIntelligence;

/// Why a grammar could not be prepared or a file could not be parsed.
///
/// Syntax errors in the source are not reported here: tree-sitter recovers and
/// [`extract`] returns what it could match.
///
/// ```
/// use repo_reaper_code_intelligence::CodeIntelligenceError;
/// use repo_reaper_types::FileType;
///
/// let error = CodeIntelligenceError::Parse {
///     file_type: FileType::Rust,
/// };
/// assert_eq!(error.to_string(), "failed to parse Rust source");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum CodeIntelligenceError {
    /// The file type has no grammar. This crate does not return it: [`extract`]
    /// gives `Ok(None)` and [`compile_language_query`] gives `Ok(())` instead.
    #[error("unsupported tree-sitter language: {0:?}")]
    UnsupportedLanguage(FileType),
    /// The grammar's ABI version is incompatible with the linked tree-sitter.
    #[error("failed to configure tree-sitter parser for {file_type:?}: {source}")]
    ParserLanguage {
        /// The language whose grammar was rejected.
        file_type: FileType,
        /// The version mismatch reported by tree-sitter.
        source: tree_sitter::LanguageError,
    },
    /// The parser stopped without producing a tree.
    #[error("failed to parse {file_type:?} source")]
    Parse {
        /// The language used for the attempt.
        file_type: FileType,
    },
    /// A bundled query does not match its grammar.
    #[error("failed to compile {file_type:?} tree-sitter query: {message}")]
    Query {
        /// The language whose query was rejected.
        file_type: FileType,
        /// The formatted tree-sitter error, with its position in the query.
        message: String,
    },
    /// A captured byte range was not valid UTF-8.
    #[error("tree-sitter captured invalid utf-8 for {file_type:?}: {source}")]
    CaptureText {
        /// The language of the parsed file.
        file_type: FileType,
        /// Where decoding failed, relative to the start of the capture.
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

/// Parses `content` and returns its symbols, imports, comments and strings.
///
/// Returns `Ok(None)` when `file_type` has no grammar. Rust, Python, JavaScript,
/// TypeScript, Go and Markdown have one. `path` is never opened. Only its
/// extension matters, and only for TypeScript: `.tsx` and `.jsx`, in any case,
/// select the TSX grammar.
///
/// Text keeps its delimiters, such as `//` or quotes, and is trimmed of
/// surrounding whitespace. Spans are 0-based, end-exclusive byte offsets into
/// `content` and cover the text before trimming. Source with syntax errors still
/// yields the features that could be matched.
///
/// Rust symbols are the names of functions, types, traits and `macro_rules!`
/// macros, and the type each `impl` is for. Type aliases and associated types count
/// as types. Modules, constants, statics and macro calls are not recorded.
///
/// A Rust raw string is recorded from its opening quote to its closing one, without
/// the `r`, `br` or `cr` prefix and the hashes. Its span covers the same bytes.
///
/// In Markdown, `#` headings are symbols and fenced code blocks are strings. A
/// frontmatter block opened by `---` on the first line is added last, without
/// its fences. It ends at the next line that is exactly `---`. Both fences may
/// have trailing whitespace and end in `\n` or `\r\n`. An empty or unclosed block
/// is not recorded.
///
/// The first call for a language compiles its query. Later calls reuse it, and
/// each thread reuses its parser.
///
/// ```
/// use std::path::Path;
///
/// use repo_reaper_code_intelligence::extract;
/// use repo_reaper_types::{DocumentField, FileType};
///
/// let source = "import os\n\ndef load():\n    return 'data'\n";
/// let parsed = extract(FileType::Python, Path::new("app.py"), source)?
///     .expect("Python has a grammar");
///
/// let found: Vec<_> = parsed
///     .features()
///     .iter()
///     .map(|feature| (feature.field, feature.text.as_str()))
///     .collect();
/// assert_eq!(
///     found,
///     [
///         (DocumentField::Import, "import os"),
///         (DocumentField::Symbol, "load"),
///         (DocumentField::StringLiteral, "'data'"),
///     ]
/// );
///
/// let span = parsed.features()[1].span.expect("parsed features have spans");
/// assert_eq!(&source[span.start..span.end], "load");
///
/// assert_eq!(extract(FileType::Toml, Path::new("Cargo.toml"), "[package]")?, None);
/// # Ok::<(), repo_reaper_code_intelligence::CodeIntelligenceError>(())
/// ```
///
/// # Errors
///
/// Fails if the bundled query or grammar cannot be loaded, if the parser yields
/// no tree, or if a capture is not valid UTF-8.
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

/// Compiles the bundled query for `file_type`, so a broken one fails early.
///
/// The result is cached for the process and shared with [`extract`]. File types
/// without a grammar return `Ok(())`. For TypeScript this checks the plain
/// grammar, not the separate TSX one.
///
/// ```
/// use repo_reaper_code_intelligence::compile_language_query;
/// use repo_reaper_types::FileType;
///
/// for file_type in [FileType::Rust, FileType::Go, FileType::Toml] {
///     assert_eq!(compile_language_query(file_type)?, ());
/// }
/// # Ok::<(), repo_reaper_code_intelligence::CodeIntelligenceError>(())
/// ```
///
/// # Errors
///
/// Returns [`CodeIntelligenceError::Query`] when the query does not match its grammar.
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
                let mut start = capture.node.start_byte();
                let mut text = capture
                    .node
                    .utf8_text(source)
                    .map_err(|source| CodeIntelligenceError::CaptureText { file_type, source })?;
                if capture.node.kind() == "raw_string_literal" {
                    // Keep the quotes, as for other strings, but not Rust's `r#`
                    // and closing hashes. Go's literals start and end at backticks.
                    let quoted = text.trim_start_matches(['b', 'c', 'r', '#']);
                    start += text.len() - quoted.len();
                    text = quoted.trim_end_matches('#');
                }
                let end = start + text.len();
                let text = text.trim().to_string();
                if text.is_empty() {
                    continue;
                }
                fields.push(DocumentFeature {
                    field,
                    text,
                    span: Some(ByteSpan { start, end }),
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

fn markdown_frontmatter(content: &str) -> Option<DocumentFeature> {
    let is_delimiter = |line: &str| line.trim_ascii_end() == "---";
    let mut lines = content.split_inclusive('\n');
    let start = lines.next().filter(|line| is_delimiter(line))?.len();
    let mut end = start;
    loop {
        let line = lines.next()?;
        if is_delimiter(line) {
            break;
        }
        end += line.len();
    }

    // The line ending before the closing delimiter is not part of the block.
    let block = &content[start..end];
    let block = block.strip_suffix('\n').unwrap_or(block);
    let block = block.strip_suffix('\r').unwrap_or(block);
    let text = block.trim();
    (!text.is_empty()).then(|| DocumentFeature {
        field: DocumentField::Frontmatter,
        text: text.to_string(),
        span: Some(ByteSpan {
            start,
            end: start + block.len(),
        }),
    })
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
    fn rust_records_every_named_type_and_macro_definition() {
        for (source, expected) in [
            ("macro_rules! check { () => {} }", &["check"][..]),
            (
                "#[macro_export]\nmacro_rules! check [ () => {} ];",
                &["check"],
            ),
            ("union Bits { int: u32, float: f32 }", &["Bits"]),
            ("pub(crate) type Pair<T> = (T, T);", &["Pair"]),
            ("fn f() { type Local = u8; }", &["f", "Local"]),
            // Associated types follow methods: both the trait's declaration and
            // the definition in an impl.
            ("trait Tr { type Item; fn f(); }", &["Tr", "Item", "f"]),
            (
                "impl Tr for S { type Item = u8; fn f() {} }",
                &["S", "Item", "f"],
            ),
            // Raw identifiers keep their prefix, whatever they name.
            ("fn r#try() {}", &["r#try"]),
            ("macro_rules! r#try { () => {} }", &["r#try"]),
            ("union r#dyn { a: u8 }", &["r#dyn"]),
            ("type r#dyn = u8;", &["r#dyn"]),
            // Uses are not declarations.
            ("fn f() { check!(); std::println!(\"x\"); }", &["f"]),
            ("check! { type Hidden = u8; }", &[]),
            ("fn f(union: Bits) -> Pair<u8> { union }", &["f"]),
            ("mod m {} const C: u8 = 0; static S: u8 = 0;", &[]),
        ] {
            let extracted = extract(FileType::Rust, Path::new("a.rs"), source)
                .unwrap()
                .unwrap();
            let symbols = texts_for(DocumentField::Symbol, extracted.features());
            assert_eq!(symbols, expected, "{source}");
        }
    }

    #[test]
    fn rust_raw_strings_drop_their_prefix_and_hashes() {
        for (literal, expected) in [
            (r##"r"a b""##, r#""a b""#),
            (r###"r#"say "hi" now"#"###, r#""say "hi" now""#),
            (r###"r##"a"# b"##"###, r##""a"# b""##),
            (r###"r#"#r#"#"###, r##""#r#""##),
            (r##"br"bytes""##, r#""bytes""#),
            (r###"br#"bytes"#"###, r#""bytes""#),
            (r##"cr"nul""##, r#""nul""#),
            (r###"cr#"nul"#"###, r#""nul""#),
            ("r\"one\n\u{e9} two\"", "\"one\n\u{e9} two\""),
            (r##"r"""##, r#""""#),
            // Other strings are recorded as written.
            (r##""a b#""##, r##""a b#""##),
            (r##"b"bytes""##, r#"b"bytes""#),
        ] {
            let source = format!("fn f() {{ g({literal}, \"next\") }}");
            let extracted = extract(FileType::Rust, Path::new("a.rs"), &source)
                .unwrap()
                .unwrap();
            let strings = texts_for(DocumentField::StringLiteral, extracted.features());
            assert_eq!(strings, [expected, "\"next\""], "{literal}");
            for feature in extracted.features() {
                let span = feature.span.unwrap();
                assert_eq!(source[span.start..span.end], feature.text, "{literal}");
            }
        }
    }

    #[test]
    fn go_raw_strings_are_recorded_as_written() {
        let source = "package a\nvar s = `br#x#`\n";
        let extracted = extract(FileType::Go, Path::new("a.go"), source)
            .unwrap()
            .unwrap();
        let strings = texts_for(DocumentField::StringLiteral, extracted.features());
        assert_eq!(strings, ["`br#x#`"]);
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

    /// Checks the frontmatter text, its span in `source`, and its first line.
    #[track_caller]
    fn assert_frontmatter(source: &str, expected: Option<&str>) {
        let extracted = extract(FileType::Markdown, Path::new("a.md"), source)
            .unwrap()
            .unwrap();
        let blocks: Vec<_> = extracted
            .features()
            .iter()
            .filter(|feature| feature.field == DocumentField::Frontmatter)
            .collect();
        let texts: Vec<_> = blocks.iter().map(|block| block.text.as_str()).collect();
        assert_eq!(texts, Vec::from_iter(expected), "{source:?}");
        for block in blocks {
            let span = block.span.unwrap();
            assert_eq!(&source[span.start..span.end], block.text, "{source:?}");
            assert_eq!(source[..span.start].lines().count(), 1, "{source:?}");
        }
    }

    #[test]
    fn frontmatter_accepts_either_line_ending() {
        for (source, expected) in [
            ("---\na: 1\nb: 2\n---\n# T\n", "a: 1\nb: 2"),
            ("---\r\na: 1\r\nb: 2\r\n---\r\n# T\r\n", "a: 1\r\nb: 2"),
            ("---\r\na: 1\nb: 2\r\n---\n# T\n", "a: 1\nb: 2"),
            ("---\na: 1\r\nb: 2\n---\r\n# T\n", "a: 1\r\nb: 2"),
            ("---\na: é\n---", "a: é"),
            ("---\r\na: é\r\n---", "a: é"),
            ("--- \t\r\na: 1\n---  \n# T\n", "a: 1"),
        ] {
            assert_frontmatter(source, Some(expected));
        }
    }

    #[test]
    fn frontmatter_ends_only_at_an_exact_delimiter_line() {
        for (source, expected) in [
            ("---\na: 1\n----\nb: 2\n---\n", "a: 1\n----\nb: 2"),
            ("---\na: 1\n---x\nb: 2\n---\n", "a: 1\n---x\nb: 2"),
            ("---\na: 1\n ---\nb: 2\n---\n", "a: 1\n ---\nb: 2"),
            ("---\r\na: 1\r\n----\r\n---\r\n", "a: 1\r\n----"),
            ("---\na: 1\n---\nbody\n---\n", "a: 1"),
        ] {
            assert_frontmatter(source, Some(expected));
        }
    }

    #[test]
    fn missing_or_empty_frontmatter_is_not_recorded() {
        for source in [
            "",
            "---",
            "---\n",
            "---\na: 1\n# T\n",
            "---\r\na: 1\r\n----\r\n",
            "---\n---\n",
            "---\r\n---\r\n",
            "---\n\n---\n",
            "---\n---\nbody\n---\n",
            "----\na: 1\n---\n",
            "----\r\na: 1\r\n---\r\n",
            "---x\na: 1\n---\n",
            "\n---\na: 1\n---\n",
        ] {
            assert_frontmatter(source, None);
        }
    }
}
