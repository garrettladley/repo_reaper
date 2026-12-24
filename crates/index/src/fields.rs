//! Borrow source fields and feed the analyzer in field order.

use std::{collections::HashMap, path::Path};

use repo_reaper_documents::FieldSpan;
use repo_reaper_tokenizer::{Config, FieldAnalyzer};
use repo_reaper_types::{DocumentFeature, DocumentField, FileType, Term};

use crate::posting::TermBuilder;

pub(crate) struct Fields {
    pub terms: HashMap<Term, TermBuilder>,
    pub lengths: [usize; DocumentField::ALL.len()],
    pub features: Vec<DocumentFeature>,
    pub spans: Vec<FieldSpan>,
}

impl Fields {
    pub fn analyze(path: &Path, content: &str, file_type: FileType, config: &Config) -> Self {
        let mut features = extract_features(path, content, file_type);
        features.retain(|feature| !feature.text.trim().is_empty());
        let spans = features
            .iter()
            .filter_map(|feature| {
                feature.span.map(|span| FieldSpan {
                    field: feature.field,
                    start_byte: span.start,
                    end_byte: span.end,
                })
            })
            .collect();
        let mut terms = HashMap::<Term, TermBuilder>::new();
        let mut lengths = [0; DocumentField::ALL.len()];
        // Fielded queries use literal code tokens everywhere. Stemming even
        // one field can hide an exact occurrence or shift phrase positions.
        let analyzer = FieldAnalyzer::Code;
        for field in DocumentField::ALL {
            let length = &mut lengths[field as usize];
            let mut emit = |term: &str| {
                let builder = if let Some(builder) = terms.get_mut(term) {
                    builder
                } else {
                    terms.entry(Term(term.to_owned())).or_default()
                };
                builder.record(field, *length);
                *length += 1;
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
                DocumentField::Content => analyzer.for_each_token(content, config, &mut emit),
                DocumentField::Identifier => FieldAnalyzer::identifiers(content, config, &mut emit),
                _ => {
                    let fragments = features
                        .iter()
                        .filter(|feature| feature.field == field)
                        .map(|feature| feature.text.as_str());
                    analyzer.for_each_fragment(fragments, config, &mut emit);
                }
            }
        }
        Self {
            terms,
            lengths,
            features,
            spans,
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
