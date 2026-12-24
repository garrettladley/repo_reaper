use std::{
    convert::Infallible,
    ops::{ControlFlow, Range},
    path::Path,
};

use repo_reaper_types::{AnalyzerField, FileType};

use crate::{
    Config,
    identifier::{Word, component_ranges, scan},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnalyzerProfile {
    file_type: FileType,
    content: FieldAnalyzer,
}

impl AnalyzerProfile {
    pub fn for_path(path: &Path) -> Self {
        Self::for_document(path, FileType::detect(path))
    }

    pub fn for_document(path: &Path, file_type: FileType) -> Self {
        let content = if file_type.is_prose(path) {
            FieldAnalyzer::Prose
        } else {
            FieldAnalyzer::Code
        };
        Self { file_type, content }
    }

    pub fn for_file_type(file_type: FileType) -> Self {
        Self::for_document(Path::new(""), file_type)
    }

    pub fn code_search() -> Self {
        Self {
            file_type: FileType::UnknownText,
            content: FieldAnalyzer::Code,
        }
    }

    pub fn file_type(self) -> FileType {
        self.file_type
    }

    pub fn analyzer_for(self, field: AnalyzerField) -> FieldAnalyzer {
        match field {
            AnalyzerField::Content => self.content,
            AnalyzerField::Comment | AnalyzerField::Frontmatter => FieldAnalyzer::Prose,
            _ => FieldAnalyzer::Code,
        }
    }

    pub fn analyze(self, field: AnalyzerField, text: &str, config: &Config) -> Vec<String> {
        self.analyzer_for(field).analyze(text, config)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldAnalyzer {
    Code,
    Prose,
}

impl FieldAnalyzer {
    pub fn analyze(self, text: &str, config: &Config) -> Vec<String> {
        let mut tokens = Vec::new();
        self.for_each_token(text, config, |word| tokens.push(word.to_owned()));
        tokens
    }

    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.tokenize", level = "trace", skip_all, fields(bytes = text.len())))]
    pub fn for_each_token(self, text: &str, config: &Config, mut emit: impl FnMut(&str)) {
        self.analyze_words(scan(text), config, |_, token| emit(token));
    }

    /// Visit each analyzer token with the original lexeme that produced it.
    /// A lexeme and all its components share the same source slice.
    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.tokenize", level = "trace", skip_all, fields(bytes = text.len())))]
    pub fn for_each_source_token<'a>(
        self,
        text: &'a str,
        config: &Config,
        mut emit: impl FnMut(&'a str, &str),
    ) {
        self.analyze_words(scan(text), config, |word, token| emit(word.raw, token));
    }

    /// Report normalized tokens together with their original lexeme's byte
    /// offset. All components of a compound point to the same source word.
    pub fn for_each_occurrence(
        self,
        text: &str,
        config: &Config,
        mut emit: impl FnMut(usize, &str),
    ) {
        let _: ControlFlow<Infallible> =
            self.try_for_each_occurrence(text, config, |offset, token| {
                emit(offset, token);
                ControlFlow::Continue(())
            });
    }

    /// Stop visiting tokens as soon as the callback returns a break value,
    /// including partway through an identifier's normalized components.
    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.tokenize", level = "trace", skip_all, fields(bytes = text.len())))]
    pub fn try_for_each_occurrence<B>(
        self,
        text: &str,
        config: &Config,
        mut emit: impl FnMut(usize, &str) -> ControlFlow<B>,
    ) -> ControlFlow<B> {
        self.try_analyze_words(scan(text), config, |word, token| {
            // Lexemes are subslices of text in source order.
            emit(word.raw.as_ptr().addr() - text.as_ptr().addr(), token)
        })
    }

    pub fn for_each_fragment<'a>(
        self,
        fragments: impl Iterator<Item = &'a str>,
        config: &Config,
        mut emit: impl FnMut(&str),
    ) {
        self.analyze_words(fragments.flat_map(scan), config, |_, token| emit(token));
    }

    /// Emit the content stream and flag the subset belonging to the
    /// identifier stream. A compound and its components share one flag.
    pub fn for_each_code_token(text: &str, _config: &Config, emit: impl FnMut(&str, bool)) {
        TokenBuffer::default().code_tokens(text, emit);
    }

    /// The identifier field is a filtered view of the source.
    pub fn identifiers(text: &str, config: &Config, mut emit: impl FnMut(&str)) {
        Self::Code.analyze_words(scan(text).filter(Word::is_compound), config, |_, token| {
            emit(token)
        });
    }

    fn analyze_words<'a>(
        self,
        words: impl Iterator<Item = Word<'a>>,
        config: &Config,
        mut visit: impl FnMut(&Word<'a>, &str),
    ) {
        let _: ControlFlow<Infallible> = self.try_analyze_words(words, config, |word, token| {
            visit(word, token);
            ControlFlow::Continue(())
        });
    }

    fn try_analyze_words<'a, B>(
        self,
        words: impl Iterator<Item = Word<'a>>,
        config: &Config,
        visit: impl FnMut(&Word<'a>, &str) -> ControlFlow<B>,
    ) -> ControlFlow<B> {
        TokenBuffer::default().visit_words(words, (self == Self::Prose).then_some(config), visit)
    }
}

/// Reuse scratch storage across independent fields. Each visit starts
/// a fresh token stream. No part of a previous input is retained by reference.
#[derive(Default)]
pub struct TokenBuffer {
    lower: String,
    joined: String,
    ranges: Vec<Range<usize>>,
}

impl TokenBuffer {
    /// Visit exact and component tokens. The flag identifies compound lexemes.
    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.tokenize.source", level = "trace", skip_all, fields(bytes = text.len())))]
    pub fn code_tokens(&mut self, text: &str, mut emit: impl FnMut(&str, bool)) {
        let _: ControlFlow<Infallible> = self.visit_words(scan(text), None, |word, token| {
            emit(token, word.is_compound());
            ControlFlow::Continue(())
        });
    }

    /// Tokenize independent fragments without joining across their boundaries.
    pub fn code_fragments<'a>(
        &mut self,
        fragments: impl Iterator<Item = &'a str>,
        mut emit: impl FnMut(&str),
    ) {
        let _: ControlFlow<Infallible> =
            self.visit_words(fragments.flat_map(scan), None, |_, token| {
                emit(token);
                ControlFlow::Continue(())
            });
    }

    fn visit_words<'a, B>(
        &mut self,
        words: impl Iterator<Item = Word<'a>>,
        prose: Option<&Config>,
        mut visit: impl FnMut(&Word<'a>, &str) -> ControlFlow<B>,
    ) -> ControlFlow<B> {
        for entry in words {
            let word = entry.raw;
            let mut emit = |token: &str| visit(&entry, token);
            let normalized = if entry.unicode_lowercase() {
                self.lower = word.to_lowercase();
                self.lower.as_str()
            } else if entry.has_uppercase() {
                self.lower.clear();
                self.lower.push_str(word);
                self.lower.make_ascii_lowercase();
                self.lower.as_str()
            } else {
                word
            };
            let mut parts = component_ranges(word);
            let first = if entry.is_compound() {
                let Some(first) = parts.next() else { continue };
                first
            } else {
                0..word.len()
            };
            if first == (0..word.len()) && !matches!(word, "_" | "-") {
                match prose {
                    None => emit(normalized)?,
                    Some(config) if !config.stop_words.contains(normalized) => {
                        emit(&config.stemmer.stem(normalized))?
                    }
                    Some(_) => {}
                }
                continue;
            }

            // A short code identifier can use its original byte ranges.
            // Case-changing Unicode and prose still need the full analyzer.
            self.ranges.clear();
            if prose.is_none() && !entry.unicode_lowercase() {
                let Some(second) = parts.next() else {
                    emit(normalized)?;
                    if first.len() < normalized.len() {
                        emit(&normalized[first])?;
                    }
                    continue;
                };
                match parts.next() {
                    Some(third) if third.end < word.len() => {
                        self.ranges.extend([first, second, third]);
                    }
                    tail => {
                        emit_short(
                            &mut self.joined,
                            normalized,
                            [
                                &normalized[first],
                                &normalized[second],
                                tail.map_or("", |r| &normalized[r]),
                            ],
                            &mut emit,
                        )?;
                        continue;
                    }
                }
            } else {
                self.ranges.push(first);
            }
            for range in parts {
                self.ranges.push(range);
            }
            self.joined.clear();
            let components = if !entry.unicode_lowercase() {
                for range in &self.ranges {
                    self.joined.push_str(&normalized[range.clone()]);
                }
                normalized
            } else {
                // Unicode lowercasing can change byte lengths and depend on
                // context. Rebase each component onto its own normalized text.
                for range in &mut self.ranges {
                    let start = self.joined.len();
                    self.joined.push_str(&word[range.clone()].to_lowercase());
                    *range = start..self.joined.len();
                }
                self.joined.as_str()
            };
            emit(normalized)?;
            if self.joined != normalized {
                emit(&self.joined)?;
            }
            if self.ranges.len() > 32 {
                // Generated symbols can have thousands of components. Avoid a
                // quadratic scan while preserving first occurrence order.
                let mut seen = std::collections::HashSet::new();
                for range in &self.ranges {
                    let part = &components[range.clone()];
                    let value = match prose {
                        None => std::borrow::Cow::Borrowed(part),
                        Some(config) if config.stop_words.contains(part) => continue,
                        Some(config) => config.stemmer.stem(part),
                    };
                    if value != self.joined && value != normalized && !seen.contains(value.as_ref())
                    {
                        emit(&value)?;
                        seen.insert(value);
                    }
                }
                continue;
            }
            // Deduplicate within a lexeme. A later occurrence still contributes to tf.
            let mut seen_stems = Vec::new();
            for (i, range) in self.ranges.iter().enumerate() {
                let part = &components[range.clone()];
                match prose {
                    None => {
                        if part != self.joined
                            && !self.ranges[..i]
                                .iter()
                                .any(|r| &components[r.clone()] == part)
                        {
                            emit(part)?;
                        }
                    }
                    Some(config) => {
                        if config.stop_words.contains(part) {
                            continue;
                        }
                        let stem = config.stemmer.stem(part);
                        if stem != self.joined && stem != normalized && !seen_stems.contains(&stem)
                        {
                            emit(&stem)?;
                            seen_stems.push(stem);
                        }
                    }
                }
            }
        }
        ControlFlow::Continue(())
    }
}

// Every nonempty part is strictly shorter than the exact and joined
// forms, so only earlier components can duplicate it.
#[inline(always)]
fn emit_short<B>(
    joined: &mut String,
    normalized: &str,
    [a, b, c]: [&str; 3],
    emit: &mut impl FnMut(&str) -> ControlFlow<B>,
) -> ControlFlow<B> {
    emit(normalized)?;
    if repo_reaper_search_kernel::join_shortens(
        normalized.as_bytes(),
        a.as_bytes(),
        b.as_bytes(),
        c.as_bytes(),
    ) {
        joined.clear();
        joined.push_str(a);
        joined.push_str(b);
        joined.push_str(c);
        emit(joined)?;
    }
    emit(a)?;
    if b != a {
        emit(b)?;
    }
    if !c.is_empty() && c != a && c != b {
        emit(c)?;
    }
    ControlFlow::Continue(())
}

#[cfg(test)]
mod tests {
    use std::{collections::HashSet, path::Path};

    use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
    use repo_reaper_types::{AnalyzerField, FileType};
    use rust_stemmers::{Algorithm, Stemmer};

    use super::AnalyzerProfile;
    use crate::Config;

    #[test]
    fn interruptible_scans_can_stop_at_every_token_boundary() {
        use std::ops::ControlFlow::{Break, Continue};

        let config = test_config();
        let long = (0..41)
            .map(|i| format!("part{i}"))
            .collect::<Vec<_>>()
            .join("_");
        let text =
            format!("the Running runningCat HTTP_csv a_a_a_id order_id_order İΔelta {long} last");
        for analyzer in [super::FieldAnalyzer::Code, super::FieldAnalyzer::Prose] {
            let mut expected = Vec::new();
            analyzer.for_each_source_token(&text, &config, |source, term| {
                expected.push((
                    source.as_ptr().addr() - text.as_ptr().addr(),
                    term.to_owned(),
                ));
            });
            for stop in 1..=expected.len() + 1 {
                let mut observed = Vec::new();
                let result = analyzer.try_for_each_occurrence(&text, &config, |offset, term| {
                    observed.push((offset, term.to_owned()));
                    if observed.len() == stop {
                        Break(offset)
                    } else {
                        Continue(())
                    }
                });
                assert_eq!(observed, expected[..stop.min(expected.len())]);
                assert_eq!(
                    result,
                    expected.get(stop - 1).map_or(Continue(()), |e| Break(e.0))
                );
            }
        }
    }

    #[test]
    fn short_names_keep_emission_order_and_do_not_carry_state_between_fields() {
        let mut buffer = super::TokenBuffer::default();
        let cases: &[(&str, &[&str])] = &[
            (
                "user_id_user",
                &["user_id_user", "useriduser", "user", "id"],
            ),
            ("HTTPServer2", &["httpserver2", "http", "server", "2"]),
            ("_x_x", &["_x_x", "xx", "x"]),
            ("__x_", &["__x_", "x"]),
            ("Δ_Δ", &["δ_δ", "δδ", "δ"]),
            ("_", &["_"]),
            ("x__", &["x__", "x_", "x", "_"]),
            ("xYx", &["xyx", "x", "yx"]),
        ];
        let mut actual = Vec::new();
        for &(text, expected) in cases {
            actual.clear();
            buffer.code_tokens(text, |token, _| actual.push(token.to_owned()));
            assert_eq!(actual, expected, "{text}");
        }
        actual.clear();
        buffer.code_fragments(cases.iter().map(|(text, _)| *text), |token| {
            actual.push(token.to_owned())
        });
        assert!(
            actual
                .iter()
                .map(String::as_str)
                .eq(cases.iter().flat_map(|(_, terms)| terms.iter().copied()))
        );
    }

    #[test]
    fn unknown_language_extensions_keep_exact_terms() {
        use std::path::Path;
        let config = test_config();
        for name in [
            "main.RS",
            "index.unseen",
            "file.swift",
            "file.sql",
            "app.C",
            "config.json",
        ] {
            let p = AnalyzerProfile::for_path(Path::new(name));
            assert_eq!(
                p.analyze(AnalyzerField::Content, "the running parser", &config),
                ["the", "running", "parser"],
                "{name}"
            );
        }
        for name in ["notes.TXT", "README", "notes.rst", "doc.MD"] {
            let p = AnalyzerProfile::for_path(Path::new(name));
            assert_eq!(
                p.analyze(AnalyzerField::Content, "the running parser", &config),
                ["run", "parser"],
                "{name}"
            );
        }
    }

    quickcheck::quickcheck! {
        fn unicode_occurrences_keep_source_offsets(text: String) -> bool {
            let config = Config { n_grams: 1, stemmer: Stemmer::create(Algorithm::English), stop_words: HashSet::new() };
            let expected = crate::lexemes(&text).flat_map(|word| {
                let offset = word.as_ptr().addr() - text.as_ptr().addr();
                crate::identifier_token_stream(word).into_iter().map(move |token| (offset, token))
            }).collect::<Vec<_>>();
            let mut actual = Vec::new();
            super::FieldAnalyzer::Code.for_each_occurrence(&text, &config, |offset, token| {
                assert!(text.is_char_boundary(offset));
                actual.push((offset, token.to_owned()));
            });
            expected == actual
        }

        fn streaming_matches_materialized_code_tokens(raw: Vec<u8>) -> bool {
            let alphabet = b"abcXYZ09_- /.";
            let text: String = raw.into_iter().map(|b| alphabet[b as usize % alphabet.len()] as char).collect();
            let expected = crate::lexemes(&text)
                .flat_map(crate::identifier_token_stream).collect::<Vec<_>>();
            let config = Config { n_grams: 1, stemmer: Stemmer::create(Algorithm::English), stop_words: HashSet::new() };
            super::FieldAnalyzer::Code.analyze(&text, &config) == expected
        }
    }

    #[test]
    fn expanded_lowercase_and_combining_marks_keep_component_boundaries() {
        let config = test_config();
        let word = "İsim_ÖğeParser";
        let tokens = super::FieldAnalyzer::Code.analyze(word, &config);
        assert_eq!(
            tokens,
            [
                "i\u{307}sim_öğeparser",
                "i\u{307}simöğeparser",
                "i\u{307}sim",
                "öğe",
                "parser"
            ]
        );
        for sample in [
            "İ_a_".repeat(128),
            "ΟΣ_ΟΣ 数据_导出 👋 выдача-заказов a\u{301}bc".into(),
        ] {
            assert_eq!(
                super::FieldAnalyzer::Code.analyze(&sample, &config),
                crate::lexemes(&sample)
                    .flat_map(crate::identifier_token_stream)
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn many_parts_stay_ordered_and_duplicate_parts_are_per_lexeme() {
        let config = test_config();
        let word = "HydrateSockets_".repeat(300);
        for analyzer in [super::FieldAnalyzer::Code, super::FieldAnalyzer::Prose] {
            let once = analyzer.analyze(&word, &config);
            assert_eq!(once.len(), 4);
            assert_eq!(
                analyzer.analyze(&format!("{word} {word}"), &config),
                [once.clone(), once].concat()
            );
            assert_eq!(
                analyzer.analyze("- -- ___ _", &config),
                ["-", "--", "-", "___", "_", "_"]
            );
        }
    }

    fn test_config() -> Config {
        Config {
            n_grams: 1,
            stemmer: Stemmer::create(Algorithm::English),
            stop_words: stop_words::get(stop_words::LANGUAGE::English)
                .par_iter()
                .map(|word| word.to_string())
                .collect::<HashSet<String>>(),
        }
    }

    #[test]
    fn detects_file_types_from_extensions_and_special_names() {
        assert_eq!(FileType::detect(Path::new("src/lib.rs")), FileType::Rust);
        assert_eq!(FileType::detect(Path::new("tool.py")), FileType::Python);
        assert_eq!(FileType::detect(Path::new("app.jsx")), FileType::JavaScript);
        assert_eq!(FileType::detect(Path::new("app.tsx")), FileType::TypeScript);
        assert_eq!(FileType::detect(Path::new("main.go")), FileType::Go);
        assert_eq!(FileType::detect(Path::new("README.md")), FileType::Markdown);
        assert_eq!(FileType::detect(Path::new("Cargo.toml")), FileType::Toml);
        assert_eq!(
            FileType::detect(Path::new(".github/workflows/ci.yml")),
            FileType::Yaml
        );
        assert_eq!(FileType::detect(Path::new("package.json")), FileType::Json);
        assert_eq!(
            FileType::detect(Path::new("scripts/run.sh")),
            FileType::Shell
        );
        assert_eq!(
            FileType::detect(Path::new("notes.txt")),
            FileType::UnknownText
        );
    }

    #[test]
    fn markdown_content_uses_prose_analysis_but_rust_content_keeps_code_terms() {
        let config = test_config();
        let markdown = AnalyzerProfile::for_file_type(FileType::Markdown).analyze(
            AnalyzerField::Content,
            "the running parser",
            &config,
        );
        let rust = AnalyzerProfile::for_file_type(FileType::Rust).analyze(
            AnalyzerField::Content,
            "the running parser",
            &config,
        );

        assert_eq!(markdown, vec!["run", "parser"]);
        assert_eq!(rust, vec!["the", "running", "parser"]);
    }

    #[test]
    fn exact_code_fields_do_not_stem_or_drop_keywords() {
        let config = test_config();
        let tokens = AnalyzerProfile::for_file_type(FileType::Rust).analyze(
            AnalyzerField::Identifier,
            "matchRunning",
            &config,
        );

        assert_eq!(tokens, vec!["matchrunning", "match", "running"]);
    }

    #[test]
    fn filename_and_path_fields_preserve_exact_forms() {
        let config = test_config();
        let profile = AnalyzerProfile::for_file_type(FileType::Python);

        assert_eq!(
            profile.analyze(AnalyzerField::FileName, "repo_reaper.py", &config),
            vec!["repo_reaper", "reporeaper", "repo", "reaper", "py"]
        );
        assert_eq!(
            profile.analyze(AnalyzerField::RelativePath, "src/query-id.py", &config),
            vec!["src", "query-id", "queryid", "query", "id", "py"]
        );
    }
}
