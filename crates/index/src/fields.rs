//! Borrow source fields and feed the analyzer in field order.

use std::{collections::HashSet, path::Path};

use indexmap::IndexMap;
use repo_reaper_code_intelligence::Hints;
use repo_reaper_search_kernel::TermMask;
use repo_reaper_tokenizer::{Config, FieldAnalyzer};
use repo_reaper_types::{DocumentFeature, DocumentField, FileType, Term};

use crate::{
    IndexMode,
    posting::{TermBuilder, TermDocument},
};

pub(crate) struct Selection<'a> {
    words: &'a HashSet<&'a str>,
    mask: TermMask,
}

impl<'a> Selection<'a> {
    pub fn new(words: &'a HashSet<&'a str>) -> Self {
        Self {
            words,
            mask: words.iter().copied().collect(),
        }
    }

    #[inline]
    fn contains(&self, token: &str) -> bool {
        self.mask.may_contain(token.as_bytes()) && self.words.contains(token)
    }
}

pub(crate) struct Fields {
    pub terms: Vec<(Term, TermDocument)>,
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
        file_type: FileType,
        config: &Config,
        mode: IndexMode,
        selected: Option<&Selection<'_>>,
    ) -> Self {
        let mut captures = Captures::default();
        if mode == IndexMode::Lexical {
            captures.lexical = Hints::scan(content);
        } else {
            captures.syntax = extract_features(path, content, file_type);
            captures
                .syntax
                .retain(|feature| !feature.text.trim().is_empty());
        }
        Self::build(path, &[content], content.len(), captures, config, selected)
    }

    /// A fragment may start in the middle of a token, string or function.
    /// Only the path and observed lexical fields are available here.
    pub fn fragments(
        path: &Path,
        regions: &[impl AsRef<str>],
        bytes: usize,
        config: &Config,
        selected: Option<&Selection<'_>>,
    ) -> Self {
        Self::build(path, regions, bytes, Captures::default(), config, selected)
    }

    fn build(
        path: &Path,
        regions: &[impl AsRef<str>],
        bytes: usize,
        captures: Captures<'_>,
        config: &Config,
        selected: Option<&Selection<'_>>,
    ) -> Self {
        // Reserve for the common small-file vocabulary. Bound speculation
        // for repetitive files and let the map grow when necessary.
        let capacity = (16 + bytes / 24).min(4096);
        let capacity = selected.map_or(capacity, |set| capacity.min(set.words.len()));
        let mut terms = IndexMap::<Term, TermBuilder>::with_capacity(capacity);
        let mut identifiers = Vec::new();
        let mut identifier_len = 0;
        let mut lengths = [0; DocumentField::ALL.len()];
        // Fielded queries use literal code tokens everywhere. Stemming even
        // one field can hide an exact occurrence or shift phrase positions.
        let analyzer = FieldAnalyzer::Code;
        for field in DocumentField::ALL {
            let length = &mut lengths[field as usize];
            let mut record = |token: &str, length: &mut usize| {
                let position = *length;
                *length += 1;
                if selected.is_some_and(|set| !set.contains(token)) {
                    return None;
                }
                let id = terms.get_index_of(token).unwrap_or_else(|| {
                    terms
                        .insert_full(Term(token.to_owned()), TermBuilder::default())
                        .0
                });
                terms[id].record(field, position);
                Some(id)
            };
            let mut emit = |term: &str| {
                record(term, length);
            };
            match field {
                DocumentField::FileName => {
                    if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                        analyzer.for_each_token(name, config, &mut emit);
                    }
                }
                DocumentField::RelativePath => {
                    analyzer.for_each_token(&path.to_string_lossy(), config, &mut emit)
                }
                DocumentField::Extension => {
                    if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                        analyzer.for_each_token(ext, config, &mut emit);
                    }
                }
                DocumentField::Content => {
                    for (i, region) in regions.iter().enumerate() {
                        if i > 0 {
                            *length = repo_reaper_search_kernel::next_region(*length)
                                .expect("content exceeds the positional index range");
                        }
                        FieldAnalyzer::for_each_code_token(
                            region.as_ref(),
                            config,
                            |term, identifier| {
                                let id = record(term, length);
                                if identifier {
                                    if let Some(id) = id {
                                        identifiers.push((identifier_len, id));
                                    }
                                    identifier_len += 1;
                                }
                            },
                        );
                    }
                }
                DocumentField::Identifier => {
                    // Entries are only appended, so token IDs remain valid
                    // while content postings finish in field order.
                    *length = identifier_len;
                    for (position, id) in identifiers.drain(..) {
                        terms[id].record(field, position);
                    }
                }
                _ => {
                    let fragments = captures
                        .syntax
                        .iter()
                        .filter(|feature| feature.field == field)
                        .map(|feature| feature.text.as_str())
                        .chain(captures.lexical.fragments(field).iter().copied());
                    analyzer.for_each_fragment(fragments, config, &mut emit);
                }
            }
        }
        let length = lengths.iter().sum();
        let terms = terms
            .into_iter()
            .map(|(term, builder)| (term, builder.finish(length, &lengths)))
            .collect();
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
            extract_string_literals(content)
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

            let line_comment = rest.find("//");
            let hash_comment = rest.find('#');
            let block_start = rest.find("/*");
            let comment_start = [line_comment, hash_comment, block_start]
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

fn extract_string_literals(content: &str) -> Vec<String> {
    let mut literals = Vec::new();
    let mut literal = String::new();
    let mut quote = None;
    let mut escaped = false;

    for character in content.chars() {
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

    fn check_streams(text: &str) {
        let config = Config {
            n_grams: 1,
            stemmer: Stemmer::create(Algorithm::English),
            stop_words: HashSet::new(),
        };
        let fields = Fields::analyze(
            Path::new("file.unseen"),
            text,
            FileType::UnknownText,
            &config,
            IndexMode::Ranked,
            None,
        );
        let content = FieldAnalyzer::Code.analyze(text, &config);
        let mut identifiers = Vec::new();
        FieldAnalyzer::identifiers(text, &config, |token| identifiers.push(token.to_owned()));
        for (field, expected) in [
            (DocumentField::Content, content),
            (DocumentField::Identifier, identifiers),
        ] {
            let mut actual = vec![None; fields.lengths[field as usize]];
            for (term, row) in &fields.terms {
                if let Some(positions) = row.field_positions(field) {
                    for pos in positions.positions() {
                        assert!(actual[pos as usize].replace(&term.0).is_none());
                    }
                }
            }
            assert!(actual.into_iter().eq(expected.iter().map(Some)));
        }
    }

    quickcheck::quickcheck! {
        fn projected_postings_equal_full_postings(text: String, seed: u8) -> bool {
            let config = Config {
                n_grams: 1,
                stemmer: Stemmer::create(Algorithm::English),
                stop_words: HashSet::new(),
            };
            let content = format!("// {text}\nfn fooBar() {{ ping_2(); ping_2(); }}");
            let analyze = |keep: Option<&Selection<'_>>| Fields::analyze(
                Path::new("src/abc.rs"), &content, FileType::Rust, &config, if seed & 1 != 0 {IndexMode::Lexical} else {IndexMode::Ranked}, keep
            );
            let full = analyze(None);
            let keep: HashSet<_> = full.terms.iter().enumerate()
                .filter(|(i, _)| seed & (1 << (i % 8)) != 0)
                .map(|(_, (term, _))| term.0.as_str()).collect();
            let sparse = analyze(Some(&Selection::new(&keep)));
            sparse.lengths == full.lengths && sparse.features == full.features
              && sparse.terms.iter().eq(full.terms.iter().filter(|(k, _)| keep.contains(k.0.as_str())))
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
            let fields = Fields::fragments(path, &[&left, &right], left.len() + right.len(), &config, None);
            let mut expected: Vec<_> = FieldAnalyzer::Code.analyze(&left, &config).into_iter().map(Some).collect();
            expected.extend(std::iter::repeat_n(None, repo_reaper_search_kernel::REGION_GAP as usize));
            expected.extend(FieldAnalyzer::Code.analyze(&right, &config).into_iter().map(Some));
            let mut actual = vec![None; fields.lengths[DocumentField::Content as usize]];
            for (term, row) in fields.terms {
                if let Some(content) = row.field_positions(DocumentField::Content) {
                    for position in content.positions() {
                        assert!(actual[position as usize].replace(term.0.clone()).is_none());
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
