//! Borrow source fields and feed the analyzer in field order.

use std::path::Path;

use repo_reaper_code_intelligence::{Hints, opens_char_literal};
use repo_reaper_documents::StaticQualitySignals;
use repo_reaper_postings::TermDocument;
use repo_reaper_reader::IndexMode;
use repo_reaper_tokenizer::TokenBuffer;
#[cfg(test)]
use repo_reaper_tokenizer::{Config, FieldAnalyzer};
use repo_reaper_types::{DocumentFeature, DocumentField, FileType};

#[cfg(test)]
mod comment_tests;
mod terms;
mod vocabulary;
pub(crate) use terms::TermBuffer;
pub(crate) use vocabulary::Selection;
use vocabulary::{Dictionary, Local, Selected};

pub(crate) struct Fields {
    pub terms: TermBuffer<TermDocument>,
    pub lengths: [usize; DocumentField::ALL.len()],
    pub features: Vec<DocumentFeature>,
}

#[derive(Default)]
struct Captures<'a> {
    syntax: Vec<DocumentFeature>,
    lexical: Hints<'a>,
}

impl Fields {
    pub fn analyze(
        path: &Path,
        content: &str,
        file_size_bytes: u64,
        file_type: FileType,
        mode: IndexMode,
        selected: Option<&Selection<'_>>,
    ) -> (Self, StaticQualitySignals) {
        let mut captures = Captures {
            lexical: Hints::for_file_type(file_type),
            ..Default::default()
        };
        let signals = if mode == IndexMode::Lexical {
            #[cfg(feature = "tracing")]
            let _span = tracing::debug_span!("rr.syntax.hints", bytes = content.len()).entered();
            StaticQualitySignals::analyze_with(path, content, file_size_bytes, |line| {
                captures.lexical.push_line(line)
            })
        } else {
            captures.syntax = extract_features(path, content, file_type);
            captures
                .syntax
                .retain(|feature| !feature.text.trim().is_empty());
            StaticQualitySignals::analyze(path, content, file_size_bytes)
        };
        (
            Self::build(path, &[content], content.len(), captures, selected),
            signals,
        )
    }

    /// A fragment may start in the middle of a token, string or function.
    /// Only the path and observed lexical fields are available here.
    pub fn fragments(
        path: &Path,
        regions: &[impl AsRef<str>],
        bytes: usize,
        selected: Option<&Selection<'_>>,
    ) -> Self {
        Self::build(path, regions, bytes, Captures::default(), selected)
    }

    fn build(
        path: &Path,
        regions: &[impl AsRef<str>],
        bytes: usize,
        captures: Captures<'_>,
        selected: Option<&Selection<'_>>,
    ) -> Self {
        if let Some(selection) = selected
            && let Some(terms) = Selected::new(selection)
        {
            return Self::collect(path, regions, captures, terms);
        }
        Self::collect(path, regions, captures, Local::new(bytes, selected))
    }

    fn collect(
        path: &Path,
        regions: &[impl AsRef<str>],
        captures: Captures<'_>,
        mut terms: impl Dictionary,
    ) -> Self {
        let mut identifiers = Vec::new();
        let mut identifier_len = 0;
        let mut lengths = [0; DocumentField::ALL.len()];
        // Fielded queries use literal code tokens everywhere. Stemming even
        // one field can hide an exact occurrence or shift phrase positions.
        let mut analyzer = TokenBuffer::default();
        for field in DocumentField::ALL {
            let length = &mut lengths[field as usize];
            let mut record = |token: &str, length: &mut usize| {
                let position = *length;
                *length += 1;
                let id = terms.id(token)?;
                terms.builder(id).record(field, position);
                Some(id)
            };
            let mut emit = |term: &str| {
                record(term, length);
            };
            match field {
                DocumentField::FileName => {
                    if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                        analyzer.code_tokens(name, |t, _| emit(t));
                    }
                }
                DocumentField::RelativePath => {
                    analyzer.code_tokens(&path.to_string_lossy(), |t, _| emit(t))
                }
                DocumentField::Extension => {
                    if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                        analyzer.code_tokens(ext, |t, _| emit(t));
                    }
                }
                DocumentField::Content => {
                    for (i, region) in regions.iter().enumerate() {
                        if i > 0 {
                            *length = repo_reaper_position_kernel::next_region(*length)
                                .expect("content exceeds the positional index range");
                        }
                        analyzer.code_tokens(region.as_ref(), |term, identifier| {
                            let id = record(term, length);
                            if identifier {
                                if let Some(id) = id {
                                    identifiers.push((identifier_len, id));
                                }
                                identifier_len += 1;
                            }
                        });
                    }
                }
                DocumentField::Identifier => {
                    // Entries are only appended, so token IDs remain valid
                    // while content postings finish in field order.
                    *length = identifier_len;
                    for (position, id) in identifiers.drain(..) {
                        terms.builder(id).record(field, position);
                    }
                }
                _ => {
                    let fragments = captures
                        .syntax
                        .iter()
                        .filter(|feature| feature.field == field)
                        .map(|feature| feature.text.as_str())
                        .chain(captures.lexical.fragments(field).iter().copied());
                    analyzer.code_fragments(fragments, &mut emit);
                }
            }
        }
        let length = lengths.iter().sum();
        let terms = terms
            .entries()
            .map(|builder| builder.finish(length, &lengths));
        Self {
            terms,
            lengths,
            features: captures.syntax,
        }
    }
}

fn extract_features(path: &Path, content: &str, file_type: FileType) -> Vec<DocumentFeature> {
    if let Ok(Some(parsed)) = repo_reaper_code_intelligence::extract(file_type, path, content) {
        return parsed.into_features();
    }
    extract_comments(content)
        .into_iter()
        .map(|text| DocumentFeature {
            field: DocumentField::Comment,
            text,
            span: None,
        })
        .chain(
            extract_string_literals(content, file_type)
                .into_iter()
                .map(|text| DocumentFeature {
                    field: DocumentField::StringLiteral,
                    text,
                    span: None,
                }),
        )
        .collect()
}

fn extract_comments(content: &str) -> Vec<String> {
    let mut comments = Vec::new();
    let mut in_block_comment = false;
    let mut block_comment = String::new();

    for line in content.lines() {
        let mut rest = line;

        loop {
            if in_block_comment {
                if let Some(end) = rest.find("*/") {
                    block_comment.push_str(&rest[..end]);
                    comments.push(std::mem::take(&mut block_comment));
                    in_block_comment = false;
                    rest = &rest[end + 2..];
                    continue;
                }

                block_comment.push_str(rest);
                block_comment.push('\n');
                break;
            }

            let block_start = rest.find("/*");
            // Never rescan later blocks on the same line. Include the opening
            // slash so the earlier line comment in "//*" still wins.
            let before = block_start.map_or(rest, |i| &rest[..=i]);
            let comment_start = [before.find("//"), before.find('#'), block_start]
                .into_iter()
                .flatten()
                .min();

            let Some(start) = comment_start else {
                break;
            };

            if Some(start) == block_start {
                rest = &rest[start + 2..];
                if let Some(end) = rest.find("*/") {
                    comments.push(rest[..end].to_string());
                    rest = &rest[end + 2..];
                    continue;
                }

                block_comment.push_str(rest);
                block_comment.push('\n');
                in_block_comment = true;
                break;
            }

            comments.push(rest[start + 1..].to_string());
            break;
        }
    }

    if !block_comment.is_empty() {
        comments.push(block_comment);
    }

    comments
}

fn extract_string_literals(content: &str, file_type: FileType) -> Vec<String> {
    let mut literals = Vec::new();
    let mut literal = String::new();
    let mut quote = None;
    let mut escaped = false;

    for (start, character) in content.char_indices() {
        if let Some(active_quote) = quote {
            if escaped {
                literal.push(character);
                escaped = false;
                continue;
            }

            if character == '\\' {
                escaped = true;
                continue;
            }

            if character == active_quote {
                literals.push(std::mem::take(&mut literal));
                quote = None;
                continue;
            }

            literal.push(character);
            continue;
        }

        if character == '\''
            && file_type == FileType::Rust
            && !opens_char_literal(&content[start + 1..])
        {
            continue;
        }

        if matches!(character, '"' | '\'' | '`') {
            quote = Some(character);
        }
    }

    literals
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use rust_stemmers::{Algorithm, Stemmer};

    use super::*;

    #[test]
    fn lexical_mode_scans_with_the_rules_of_the_file_type() {
        let source = "fn f(x: &'a str) {} // note";
        let comments = |path: &str| {
            let path = Path::new(path);
            let (fields, _) = Fields::analyze(
                path,
                source,
                source.len() as u64,
                FileType::detect(path),
                IndexMode::Lexical,
                None,
            );
            fields.lengths[DocumentField::Comment as usize]
        };
        assert_eq!(comments("a.rs"), 1);
        // Without a known language, the quote may open a string.
        assert_eq!(comments("a.unseen"), 0);
    }

    #[test]
    fn raw_identifiers_are_symbols_under_their_bare_name() {
        let source = "fn r#type() {}";
        for mode in [
            IndexMode::Lexical,
            #[cfg(feature = "tree-sitter")]
            IndexMode::Ranked,
        ] {
            let (fields, _) = Fields::analyze(
                Path::new("a.rs"),
                source,
                source.len() as u64,
                FileType::Rust,
                mode,
                None,
            );
            assert!(
                fields.terms.iter().any(|(term, row)| {
                    term == "type" && row.field_positions(DocumentField::Symbol).is_some()
                }),
                "{mode:?}"
            );
        }
    }

    #[test]
    fn unparsed_rust_quotes_open_only_char_literals() {
        let strings = |source: &str| extract_string_literals(source, FileType::Rust);
        for code in [
            "fn f<'a, 'b: 'a>(x: &'static str, y: Ref<'_, T>) {}",
            "impl<'é> Trait for &'é str {}",
            "'outer: loop { break 'outer; }",
            "fn f(x: &'a str) {} // don't",
        ] {
            let source = format!("{code}\nlet s = \"it's\\nafter\";");
            assert_eq!(strings(&source), ["it'snafter"], "{code}");
        }
        assert_eq!(
            strings(r#"f::<'a>('b', b'"', '\'', '\\', '\u{e9}', '😀')"#),
            ["b", "\"", "'", "\\", "u{e9}", "😀"]
        );
        assert_eq!(strings("f(\"two\nlines\")"), ["two\nlines"]);
    }

    #[test]
    fn other_unparsed_languages_keep_single_quoted_strings() {
        for file_type in [FileType::Toml, FileType::Shell, FileType::UnknownText] {
            assert_eq!(
                extract_string_literals("a = 'one' + 'b' + `two` + \"three\"", file_type),
                ["one", "b", "two", "three"]
            );
        }
    }

    #[cfg(not(feature = "tree-sitter"))]
    #[test]
    fn rust_without_a_parser_indexes_strings_and_not_lifetimes() {
        let source = "fn f(x: &'a str) { g(\"real\") }\nfn h(y: &'b str) {}";
        let (fields, _) = Fields::analyze(
            Path::new("a.rs"),
            source,
            source.len() as u64,
            FileType::Rust,
            IndexMode::Ranked,
            None,
        );
        let strings: Vec<_> = fields
            .features
            .iter()
            .filter(|feature| feature.field == DocumentField::StringLiteral)
            .map(|feature| feature.text.as_str())
            .collect();
        assert_eq!(strings, ["real"]);
    }

    #[test]
    fn projection_keeps_first_seen_order_across_the_dictionary_limit() {
        let cap = repo_reaper_search_kernel::MAX_QUERY_TERMS;
        // Equal byte lengths and initial bytes exercise a single long chain.
        let words: Vec<_> = (0..=cap).map(|i| format!("δ{i:04}")).collect();
        let source = words
            .iter()
            .rev()
            .chain(&words)
            .cloned()
            .collect::<Vec<_>>()
            .join(" ");
        let analyze = |selection: Option<&Selection<'_>>| {
            Fields::analyze(
                Path::new("names"),
                &source,
                source.len() as u64,
                FileType::Rust,
                IndexMode::Lexical,
                selection,
            )
            .0
        };
        let full = analyze(None);
        for size in [0, 1, cap - 1, cap, cap + 1] {
            let keep: HashSet<_> = words[..size].iter().map(String::as_str).collect();
            let filtered = analyze(Some(&Selection::new(&keep)));
            assert_eq!(filtered.lengths, full.lengths);
            assert_eq!(filtered.terms.len(), size);
            assert!(
                filtered.terms.iter().eq(full
                    .terms
                    .iter()
                    .filter(|(term, _)| { keep.contains(term) }))
            );
        }
    }

    fn check_streams(text: &str) {
        let config = Config {
            n_grams: 1,
            stemmer: Stemmer::create(Algorithm::English),
            stop_words: HashSet::new(),
        };
        let fields = Fields::analyze(
            Path::new("file.unseen"),
            text,
            text.len() as u64,
            FileType::UnknownText,
            IndexMode::Ranked,
            None,
        )
        .0;
        let content = FieldAnalyzer::Code.analyze(text, &config);
        let mut identifiers = Vec::new();
        FieldAnalyzer::identifiers(text, &config, |token| identifiers.push(token.to_owned()));
        for (field, expected) in [
            (DocumentField::Content, content),
            (DocumentField::Identifier, identifiers),
        ] {
            let mut actual = vec![None; fields.lengths[field as usize]];
            for (term, row) in fields.terms.iter() {
                if let Some(positions) = row.field_positions(field) {
                    for pos in positions.positions() {
                        assert!(actual[pos as usize].replace(term).is_none());
                    }
                }
            }
            assert!(
                actual
                    .into_iter()
                    .eq(expected.iter().map(|t| Some(t.as_str())))
            );
        }
    }

    quickcheck::quickcheck! {
        fn shared_source_pass_reproduces_standalone_hints(text: String) -> bool {
            let content = format!("/* note\r\n */ \u{2002}pub fn a() {{}}\r\n{text}\n\"\"\"more\ntext\"\"\" # tail\r");
            let path = Path::new("file.unseen");
            let captures = Captures { lexical: Hints::scan(&content), ..Default::default() };
            let reference = Fields::build(path, &[&content], content.len(), captures, None);
            let (fields, signals) = Fields::analyze(
                path, &content, 42, FileType::UnknownText, IndexMode::Lexical, None,
            );
            signals == StaticQualitySignals::analyze(path, &content, 42)
                && reference.lengths == fields.lengths
                && reference.terms.iter().eq(fields.terms.iter())
        }

        fn projected_postings_equal_full_postings(text: String, seed: u8) -> bool {
            let content = format!("// {text}\nfn fooBar() {{ ping_2(); ping_2(); }}");
            let analyze = |keep: Option<&Selection<'_>>| Fields::analyze(
                Path::new("src/abc.rs"), &content, content.len() as u64, FileType::Rust, if seed & 1 != 0 {IndexMode::Lexical} else {IndexMode::Ranked}, keep
            ).0;
            let full = analyze(None);
            let keep: HashSet<_> = full.terms.iter().enumerate()
                .filter(|(i, _)| seed & (1 << (i % 8)) != 0)
                .map(|(_, (term, _))| term).collect();
            let sparse = analyze(Some(&Selection::new(&keep)));
            sparse.lengths == full.lengths && sparse.features == full.features
              && sparse.terms.iter().eq(full.terms.iter().filter(|(k, _)| keep.contains(k)))
        }

        fn field_positions_match_separate_token_streams(text: String) -> bool {
            check_streams(&text);
            true
        }

        fn disjoint_sources_preserve_internal_positions(left: String, right: String) -> bool {
            let config = Config {
                n_grams: 1,
                stemmer: Stemmer::create(Algorithm::English),
                stop_words: HashSet::new(),
            };
            let path = Path::new("file.rs");
            let fields = Fields::fragments(path, &[&left, &right], left.len() + right.len(), None);
            let mut expected: Vec<_> = FieldAnalyzer::Code.analyze(&left, &config).into_iter().map(Some).collect();
            expected.extend(std::iter::repeat_n(None, repo_reaper_position_kernel::REGION_GAP as usize));
            expected.extend(FieldAnalyzer::Code.analyze(&right, &config).into_iter().map(Some));
            let mut actual = vec![None; fields.lengths[DocumentField::Content as usize]];
            for (term, row) in fields.terms.iter() {
                if let Some(content) = row.field_positions(DocumentField::Content) {
                    for position in content.positions() {
                        assert!(actual[position as usize].replace(term.to_owned()).is_none());
                    }
                }
            }
            fields.features.is_empty() && actual == expected
        }
    }

    #[test]
    fn pending_positions_survive_growth_and_repeated_words() {
        let text = (0..2048)
            .map(|i| format!("a_{i} a A42 İsim_ÖğeParser {}\n", "b-".repeat(i % 7)))
            .collect::<String>();
        check_streams(&text);
    }
}
