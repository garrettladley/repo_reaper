use std::{ops::Range, path::Path};

use repo_reaper_types::{AnalyzerField, FileType};

use crate::{
    Config,
    identifier::{component_ranges, has_identifier_shape, lexemes},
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
        self.analyze_words(lexemes(text), config, |_, token| emit(token));
    }

    /// Report normalized tokens together with their original lexeme's byte
    /// offset. All components of a compound point to the same source word.
    pub fn for_each_occurrence(
        self,
        text: &str,
        config: &Config,
        mut emit: impl FnMut(usize, &str),
    ) {
        self.analyze_words(lexemes(text), config, |raw, token| {
            // lexemes returns subslices of text in source order.
            emit(raw.as_ptr().addr() - text.as_ptr().addr(), token);
        });
    }

    pub fn for_each_fragment<'a>(
        self,
        fragments: impl Iterator<Item = &'a str>,
        config: &Config,
        mut emit: impl FnMut(&str),
    ) {
        self.analyze_words(fragments.flat_map(lexemes), config, |_, token| emit(token));
    }

    /// The identifier field is a filtered view of the source.
    pub fn identifiers(text: &str, config: &Config, mut emit: impl FnMut(&str)) {
        Self::Code.analyze_words(
            lexemes(text).filter(|w| has_identifier_shape(w)),
            config,
            |_, token| emit(token),
        );
    }

    fn analyze_words<'a>(
        self,
        words: impl Iterator<Item = &'a str>,
        config: &Config,
        mut visit: impl FnMut(&'a str, &str),
    ) {
        let mut buffer = TokenBuffer::default();
        for word in words {
            let mut emit = |token: &str| visit(word, token);
            let mut parts = component_ranges(word);
            let Some(first) = parts.next() else { continue };
            let normalized = if word.bytes().any(|b| b.is_ascii_uppercase()) {
                buffer.lower.clear();
                buffer.lower.push_str(word);
                buffer.lower.make_ascii_lowercase();
                buffer.lower.as_str()
            } else {
                word
            };
            if first == (0..word.len()) && !matches!(word, "_" | "-") {
                match self {
                    Self::Code => emit(normalized),
                    Self::Prose if !config.stop_words.contains(normalized) => {
                        emit(&config.stemmer.stem(normalized))
                    }
                    Self::Prose => {}
                }
                continue;
            }

            buffer.ranges.clear();
            buffer.ranges.push(first);
            buffer.ranges.extend(parts);
            buffer.joined.clear();
            for range in &buffer.ranges {
                buffer.joined.push_str(&normalized[range.clone()]);
            }
            emit(normalized);
            if buffer.joined != normalized {
                emit(&buffer.joined);
            }
            if buffer.ranges.len() > 32 {
                // Generated symbols can have thousands of components. Avoid a
                // quadratic scan while preserving first occurrence order.
                let mut seen = std::collections::HashSet::new();
                for range in &buffer.ranges {
                    let part = &normalized[range.clone()];
                    let value = match self {
                        Self::Code => std::borrow::Cow::Borrowed(part),
                        Self::Prose if config.stop_words.contains(part) => continue,
                        Self::Prose => config.stemmer.stem(part),
                    };
                    if value != buffer.joined
                        && value != normalized
                        && !seen.contains(value.as_ref())
                    {
                        emit(&value);
                        seen.insert(value);
                    }
                }
                continue;
            }
            // Deduplicate within a lexeme. A later occurrence still contributes to tf.
            let mut seen_stems = Vec::new();
            for (i, range) in buffer.ranges.iter().enumerate() {
                let part = &normalized[range.clone()];
                match self {
                    Self::Code => {
                        if part != buffer.joined
                            && !buffer.ranges[..i]
                                .iter()
                                .any(|r| &normalized[r.clone()] == part)
                        {
                            emit(part);
                        }
                    }
                    Self::Prose => {
                        if config.stop_words.contains(part) {
                            continue;
                        }
                        let stem = config.stemmer.stem(part);
                        if stem != buffer.joined
                            && stem != normalized
                            && !seen_stems.contains(&stem)
                        {
                            emit(&stem);
                            seen_stems.push(stem);
                        }
                    }
                }
            }
        }
    }
}

#[derive(Default)]
struct TokenBuffer {
    lower: String,
    joined: String,
    ranges: Vec<Range<usize>>,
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
