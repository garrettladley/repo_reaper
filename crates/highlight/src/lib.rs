//! Classify source bytes for syntax coloring with each grammar's upstream
//! tree-sitter highlights query.
//!
//! [`highlight`] returns [`HighlightSpan`]s, not escape codes, so each output
//! picks its own colors. Rust, Python, JavaScript, TypeScript and Go have a
//! grammar. Other file types return `Ok(None)`.
//!
//! ```
//! use std::path::Path;
//!
//! use repo_reaper_highlight::{Highlight, highlight};
//! use repo_reaper_types::{ByteSpan, FileType};
//!
//! let source = "fn main() {} // entry point";
//! let all = ByteSpan { start: 0, end: source.len() };
//! let spans = highlight(FileType::Rust, Path::new("main.rs"), source, all)?
//!     .expect("Rust has a grammar");
//! assert_eq!(spans[0].highlight, Highlight::Keyword);
//! assert_eq!(&source[spans[0].span.start..spans[0].span.end], "fn");
//! # Ok::<(), repo_reaper_highlight::HighlightError>(())
//! ```

use std::{cell::Cell, path::Path, sync::LazyLock};

use repo_reaper_types::{ByteSpan, FileType};
use tree_sitter::Language;
use tree_sitter_highlight::{HighlightConfiguration, HighlightEvent, Highlighter};

/// A kind of source token that output can color.
///
/// The variants group tree-sitter's standard capture names: `function.method`
/// and `function.macro` are both [`Highlight::Function`], for example.
///
/// ```
/// use repo_reaper_highlight::Highlight;
///
/// assert_ne!(Highlight::Comment, Highlight::String);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Highlight {
    /// An attribute or decorator, such as `#[derive(Debug)]` or a JSX attribute.
    Attribute,
    /// A line, block or doc comment.
    Comment,
    /// A number, boolean, built-in constant or string escape.
    Constant,
    /// A function, method or macro name at its definition or call.
    Function,
    /// A keyword, or a built-in variable such as `self` or `this`.
    Keyword,
    /// A string or character literal.
    String,
    /// A type, constructor or JSX tag name.
    Type,
}

/// A byte range of source text and how to color it.
///
/// ```
/// use repo_reaper_highlight::{Highlight, HighlightSpan};
/// use repo_reaper_types::ByteSpan;
///
/// let source = "fn main() {}";
/// let span = HighlightSpan {
///     highlight: Highlight::Keyword,
///     span: ByteSpan { start: 0, end: 2 },
/// };
/// assert_eq!(&source[span.span.start..span.span.end], "fn");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HighlightSpan {
    /// How to color the bytes.
    pub highlight: Highlight,
    /// 0-based, end-exclusive byte offsets into the highlighted source.
    pub span: ByteSpan,
}

/// Why a file could not be highlighted.
///
/// ```
/// use repo_reaper_highlight::HighlightError;
/// use repo_reaper_types::FileType;
///
/// let error = HighlightError::Parse {
///     file_type: FileType::Go,
/// };
/// assert_eq!(error.to_string(), "failed to highlight Go source");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum HighlightError {
    /// A bundled highlights query does not match its grammar.
    #[error("failed to compile {file_type:?} highlights query: {message}")]
    Query {
        /// The language whose query was rejected.
        file_type: FileType,
        /// The formatted tree-sitter error, with its position in the query.
        message: String,
    },
    /// The parser stopped without producing a tree.
    #[error("failed to highlight {file_type:?} source")]
    Parse {
        /// The language used for the attempt.
        file_type: FileType,
    },
}

/// Colors the bytes of `source` in `within`, or returns `Ok(None)` when
/// `file_type` has no grammar.
///
/// `path` is never opened. Only its extension matters, and only for
/// TypeScript: `.tsx` and `.jsx`, in any case, select the TSX grammar.
///
/// All of `source` is parsed, so pass the whole file or a window around the
/// range. Text before `within` lets a range that starts inside a comment or
/// string be colored as one, and text after it completes a function or type
/// that the range cuts off. Parsing costs time in proportion to the text. When
/// only the range is at hand, pass it alone: the parser recovers, but a range
/// that opens inside a comment is then colored as code.
///
/// Spans are sorted, do not overlap, lie inside `within` and are offsets into
/// `source`. Bytes without a span, such as names and punctuation, are plain.
/// Touching spans never share a [`Highlight`]. Offsets past the end of
/// `source` are clamped.
///
/// The first call for a language compiles its query. Later calls reuse it, and
/// each thread reuses its parser.
///
/// ```
/// use std::path::Path;
///
/// use repo_reaper_highlight::{Highlight, highlight};
/// use repo_reaper_types::{ByteSpan, FileType};
///
/// let source = "/* opens\n   closes */ fn main() {}\n";
/// let second_line = ByteSpan { start: 9, end: source.len() };
/// let found: Vec<_> = highlight(FileType::Rust, Path::new("main.rs"), source, second_line)?
///     .expect("Rust has a grammar")
///     .iter()
///     .map(|s| (s.highlight, &source[s.span.start..s.span.end]))
///     .collect();
/// assert_eq!(
///     found,
///     [
///         (Highlight::Comment, "   closes */"),
///         (Highlight::Keyword, "fn"),
///         (Highlight::Function, "main"),
///     ]
/// );
///
/// let toml = ByteSpan { start: 0, end: 9 };
/// assert_eq!(highlight(FileType::Toml, Path::new("Cargo.toml"), "[package]", toml)?, None);
/// # Ok::<(), repo_reaper_highlight::HighlightError>(())
/// ```
///
/// # Errors
///
/// Fails if the bundled query does not match its grammar or the parser yields
/// no tree.
#[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.syntax.highlight", level = "debug", skip_all, fields(language = ?file_type, bytes = within.end)))]
pub fn highlight(
    file_type: FileType,
    path: &Path,
    source: &str,
    within: ByteSpan,
) -> Result<Option<Vec<HighlightSpan>>, HighlightError> {
    let Some(config) = config_for(file_type, path)? else {
        return Ok(None);
    };
    let end = within.end.min(source.len());
    let start = within.start.min(end);
    HIGHLIGHTER
        .with(|slot| {
            // Taking the highlighter also allows reentrant calls. A failed
            // parse discards it instead of resuming it on an unrelated file.
            let mut highlighter = slot.take().unwrap_or_default();
            let spans = spans(&mut highlighter, config, source.as_bytes(), start..end)?;
            slot.set(Some(highlighter));
            Ok(spans)
        })
        .map(Some)
        .map_err(|_: tree_sitter_highlight::Error| HighlightError::Parse { file_type })
}

/// Capture names, matched by tree-sitter's longest dotted prefix, and their colors.
///
/// Plain entries end the color of an enclosing capture, such as the string
/// around `${name}` in a JavaScript template.
const CAPTURES: &[(&str, Option<Highlight>)] = &[
    ("attribute", Some(Highlight::Attribute)),
    ("comment", Some(Highlight::Comment)),
    ("constant", Some(Highlight::Constant)),
    ("number", Some(Highlight::Constant)),
    ("escape", Some(Highlight::Constant)),
    ("constructor", Some(Highlight::Type)),
    ("type", Some(Highlight::Type)),
    ("tag", Some(Highlight::Type)),
    ("function", Some(Highlight::Function)),
    ("keyword", Some(Highlight::Keyword)),
    ("variable.builtin", Some(Highlight::Keyword)),
    ("string", Some(Highlight::String)),
    ("embedded", None),
    ("operator", None),
    ("property", None),
    ("punctuation", None),
    ("variable", None),
];

thread_local! {
    static HIGHLIGHTER: Cell<Option<Highlighter>> = const { Cell::new(None) };
}

fn compile(
    language: Language,
    name: &str,
    queries: &[&str],
) -> Result<HighlightConfiguration, String> {
    let mut config = HighlightConfiguration::new(language, name, &queries.join("\n"), "", "")
        .map_err(|e| e.to_string())?;
    let names: Vec<&str> = CAPTURES.iter().map(|(name, _)| *name).collect();
    config.configure(&names);
    Ok(config)
}

fn is_tsx(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("tsx") || ext.eq_ignore_ascii_case("jsx"))
}

fn config_for(
    file_type: FileType,
    path: &Path,
) -> Result<Option<&'static HighlightConfiguration>, HighlightError> {
    // Queries are joined in the order each grammar's tree-sitter.json lists
    // them, because the first pattern to capture a node wins.
    macro_rules! config {
        ($language:expr, $name:literal, $($query:expr),+ $(,)?) => {{
            static ENTRY: LazyLock<Result<HighlightConfiguration, String>> =
                LazyLock::new(|| compile($language.into(), $name, &[$($query),+]));
            ENTRY.as_ref()
        }};
    }
    let entry = match file_type {
        FileType::Rust => config!(
            tree_sitter_rust::LANGUAGE,
            "rust",
            tree_sitter_rust::HIGHLIGHTS_QUERY,
        ),
        FileType::Python => config!(
            tree_sitter_python::LANGUAGE,
            "python",
            tree_sitter_python::HIGHLIGHTS_QUERY,
        ),
        FileType::JavaScript => config!(
            tree_sitter_javascript::LANGUAGE,
            "javascript",
            tree_sitter_javascript::HIGHLIGHT_QUERY,
            tree_sitter_javascript::JSX_HIGHLIGHT_QUERY,
        ),
        FileType::TypeScript if is_tsx(path) => config!(
            tree_sitter_typescript::LANGUAGE_TSX,
            "tsx",
            tree_sitter_typescript::HIGHLIGHTS_QUERY,
            tree_sitter_javascript::JSX_HIGHLIGHT_QUERY,
            tree_sitter_javascript::HIGHLIGHT_QUERY,
        ),
        FileType::TypeScript => config!(
            tree_sitter_typescript::LANGUAGE_TYPESCRIPT,
            "typescript",
            tree_sitter_typescript::HIGHLIGHTS_QUERY,
            tree_sitter_javascript::HIGHLIGHT_QUERY,
        ),
        FileType::Go => config!(
            tree_sitter_go::LANGUAGE,
            "go",
            tree_sitter_go::HIGHLIGHTS_QUERY,
        ),
        _ => return Ok(None),
    };
    entry.map(Some).map_err(|message| HighlightError::Query {
        file_type,
        message: message.clone(),
    })
}

fn spans(
    highlighter: &mut Highlighter,
    config: &HighlightConfiguration,
    source: &[u8],
    within: std::ops::Range<usize>,
) -> Result<Vec<HighlightSpan>, tree_sitter_highlight::Error> {
    let mut spans: Vec<HighlightSpan> = Vec::new();
    let mut open: Vec<Option<Highlight>> = Vec::new();
    for event in highlighter.highlight(config, source, None, |_| None)? {
        match event? {
            HighlightEvent::HighlightStart(index) => open.push(CAPTURES[index.0].1),
            HighlightEvent::HighlightEnd => {
                open.pop();
            }
            HighlightEvent::Source { start: from, end } => {
                if from >= within.end {
                    // Events come in source order, so the rest is past the range.
                    break;
                }
                let (from, end) = (from.max(within.start), end.min(within.end));
                let Some(&Some(highlight)) = open.last() else {
                    continue;
                };
                if from >= end {
                    continue;
                }
                match spans.last_mut() {
                    Some(last) if last.highlight == highlight && last.span.end == from => {
                        last.span.end = end;
                    }
                    _ => spans.push(HighlightSpan {
                        highlight,
                        span: ByteSpan { start: from, end },
                    }),
                }
            }
        }
    }
    Ok(spans)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use repo_reaper_types::{ByteSpan, FileType};

    use super::{Highlight, highlight};

    fn found<'s>(file_type: FileType, path: &str, source: &'s str) -> Vec<(Highlight, &'s str)> {
        let all = ByteSpan {
            start: 0,
            end: source.len(),
        };
        highlight(file_type, Path::new(path), source, all)
            .unwrap()
            .expect("the language has a grammar")
            .iter()
            .map(|s| (s.highlight, &source[s.span.start..s.span.end]))
            .collect()
    }

    #[test]
    fn every_bundled_query_compiles_and_colors_its_language() {
        let cases = [
            (
                FileType::Rust,
                "a.rs",
                "// note\nfn run() -> u8 { 1 }\n",
                "fn",
            ),
            (
                FileType::Python,
                "a.py",
                "# note\ndef run():\n    return 1\n",
                "def",
            ),
            (
                FileType::JavaScript,
                "a.js",
                "// note\nfunction run() { return 1 }\n",
                "function",
            ),
            (
                FileType::JavaScript,
                "a.jsx",
                "// note\nconst a = <div id=\"x\" />;\n",
                "const",
            ),
            (
                FileType::TypeScript,
                "a.ts",
                "// note\nfunction run(): number { return 1 }\n",
                "function",
            ),
            (
                FileType::TypeScript,
                "a.tsx",
                "// note\nconst a: number = <b />;\n",
                "const",
            ),
            (
                FileType::Go,
                "a.go",
                "// note\nfunc run() int { return 1 }\n",
                "func",
            ),
        ];
        for (file_type, path, source, keyword) in cases {
            let spans = found(file_type, path, source);
            let comment = if file_type == FileType::Python {
                "# note"
            } else {
                "// note"
            };
            assert!(
                spans.contains(&(Highlight::Comment, comment)),
                "{path}: {spans:?}"
            );
            assert!(
                spans.contains(&(Highlight::Keyword, keyword)),
                "{path}: {spans:?}"
            );
        }
    }

    #[test]
    fn languages_without_a_grammar_are_plain() {
        let within = ByteSpan { start: 0, end: 4 };
        for file_type in [FileType::Markdown, FileType::Toml, FileType::UnknownText] {
            assert_eq!(
                highlight(file_type, Path::new("x"), "# hi", within).unwrap(),
                None
            );
        }
    }

    #[test]
    fn a_range_that_starts_inside_a_string_is_colored_as_one() {
        let source = "let s = r#\"\nfn fake() {}\n\"#;\nfn real() {}\n";
        let start = source.find("fn fake").unwrap();
        let within = ByteSpan {
            start,
            end: source.len(),
        };
        let found: Vec<_> = highlight(FileType::Rust, Path::new("a.rs"), source, within)
            .unwrap()
            .unwrap()
            .iter()
            .map(|s| (s.highlight, &source[s.span.start..s.span.end]))
            .collect();
        assert_eq!(found[0], (Highlight::String, "fn fake() {}\n\"#"));
        assert!(found.contains(&(Highlight::Function, "real")), "{found:?}");
    }

    #[test]
    fn text_after_the_range_completes_a_function_it_cuts_off() {
        let source = "fn score<I>(\n    index: &I,\n) -> f64 {\n    0.0\n}\n";
        let within = ByteSpan { start: 0, end: 12 };
        let found: Vec<_> = highlight(FileType::Rust, Path::new("a.rs"), source, within)
            .unwrap()
            .unwrap()
            .iter()
            .map(|s| (s.highlight, &source[s.span.start..s.span.end]))
            .collect();
        assert_eq!(
            found,
            [
                (Highlight::Keyword, "fn"),
                (Highlight::Function, "score"),
                (Highlight::Type, "I"),
            ]
        );
    }

    #[test]
    fn spans_are_sorted_disjoint_merged_and_inside_the_range() {
        let source = "/// doc\n/// more\nfn a(x: &str) -> bool { x == \"\\n\" || true }\n";
        for start in 0..source.len() {
            for end in [
                start,
                (start + 7).min(source.len()),
                source.len(),
                source.len() + 9,
            ] {
                let within = ByteSpan { start, end };
                let spans = highlight(FileType::Rust, Path::new("a.rs"), source, within)
                    .unwrap()
                    .unwrap();
                for s in &spans {
                    assert!(
                        start <= s.span.start && s.span.start < s.span.end,
                        "{spans:?}"
                    );
                    assert!(s.span.end <= end.min(source.len()), "{spans:?}");
                }
                for pair in spans.windows(2) {
                    assert!(pair[0].span.end <= pair[1].span.start, "{spans:?}");
                    assert!(
                        pair[0].span.end < pair[1].span.start
                            || pair[0].highlight != pair[1].highlight,
                        "{spans:?}"
                    );
                }
            }
        }
    }
}
