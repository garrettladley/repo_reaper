//! Build immutable postings and metadata before assigning a document ID.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use repo_reaper_corpus::IndexCorpusDocument;
use repo_reaper_documents::{DocumentMetadataUpdate, FieldSpan, StaticQualitySignals};
use repo_reaper_postings::TermDocument;
use repo_reaper_reader::IndexMode;
use repo_reaper_tokenizer::Config;
use repo_reaper_types::{DocumentField, FileType, Term};

use crate::fields::{Fields, Selection};

#[derive(Debug)]
pub(crate) struct ProcessedDocument {
    pub metadata: DocumentMetadataUpdate,
    pub terms: DocumentTerms,
}

/// Plain analyzers already own their token strings. Lexical and syntax
/// analyzers share one buffer for all distinct spellings in a file.
#[derive(Debug)]
pub(crate) enum DocumentTerms {
    Owned(Vec<(Term, TermDocument)>),
    Buffered(crate::fields::TermBuffer<TermDocument>),
}

impl ProcessedDocument {
    pub fn plain<F>(document: IndexCorpusDocument, transform_fn: &F) -> Self
    where
        F: Fn(&str) -> HashMap<Term, u32> + Sync + ?Sized,
    {
        let frequencies = transform_fn(&document.content);
        let quality = StaticQualitySignals::analyze(
            &document.path,
            &document.content,
            document.file_size_bytes,
        );
        Self::frequencies(document.path, quality, frequencies)
    }

    fn frequencies(
        path: PathBuf,
        quality_signals: StaticQualitySignals,
        frequencies: HashMap<Term, u32>,
    ) -> Self {
        let length = frequencies.values().map(|&count| count as usize).sum();
        let terms = frequencies
            .into_iter()
            .map(|(term, frequency)| (term, TermDocument::unfielded(length, frequency as usize)))
            .collect();
        ProcessedDocument {
            terms: DocumentTerms::Owned(terms),
            metadata: DocumentMetadataUpdate {
                field_lengths: Default::default(),
                field_spans: Vec::new(),
                features: Vec::new(),
                token_length: length,
                file_size_bytes: quality_signals.file_size_bytes,
                file_type: FileType::UnknownText,
                quality_signals,
                path,
            },
        }
    }

    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.index.document", level = "debug", skip_all, fields(bytes = document.content.len(), projected = selected.is_some(), ?mode)))]
    pub fn analyze(
        document: IndexCorpusDocument,
        config: &Config,
        mode: IndexMode,
        selected: Option<&Selection<'_>>,
    ) -> Self {
        if mode == IndexMode::Plain {
            return Self::plain(document, &|text| {
                repo_reaper_tokenizer::n_gram_transform(text, config)
            });
        }
        let file_type = FileType::detect(&document.path);
        let (fields, quality) = Fields::analyze(
            &document.path,
            &document.content,
            document.file_size_bytes,
            file_type,
            mode,
            selected,
        );
        Self::from_fields(document.path, quality, fields, file_type, mode)
    }

    pub fn fragments(
        path: &Path,
        regions: &[impl AsRef<str>],
        config: &Config,
        mode: IndexMode,
        selected: Option<&Selection<'_>>,
    ) -> Self {
        let bytes: usize = regions.iter().map(|region| region.as_ref().len()).sum();
        let quality = StaticQualitySignals::analyze(path, "", bytes as u64);
        if mode == IndexMode::Plain {
            let mut counts = HashMap::new();
            for region in regions {
                for (term, count) in
                    repo_reaper_tokenizer::n_gram_transform(region.as_ref(), config)
                {
                    *counts.entry(term).or_default() += count;
                }
            }
            return Self::frequencies(path.to_owned(), quality, counts);
        }
        let fields = Fields::fragments(path, regions, bytes, selected);
        Self::from_fields(
            path.to_owned(),
            quality,
            fields,
            FileType::detect(path),
            mode,
        )
    }

    fn from_fields(
        path: PathBuf,
        quality_signals: StaticQualitySignals,
        fields: Fields,
        file_type: FileType,
        mode: IndexMode,
    ) -> Self {
        let features = if mode == IndexMode::Fielded {
            fields.features
        } else {
            Vec::new()
        };
        let field_spans = features
            .iter()
            .filter_map(|feature| {
                feature.span.map(|span| FieldSpan {
                    field: feature.field,
                    start_byte: span.start,
                    end_byte: span.end,
                })
            })
            .collect();
        let token_length = fields.lengths.iter().sum();
        let field_lengths = DocumentField::ALL
            .into_iter()
            .map(|field| (field, fields.lengths[field as usize]))
            .filter(|&(_, length)| length > 0)
            .collect();
        ProcessedDocument {
            terms: DocumentTerms::Buffered(fields.terms),
            metadata: DocumentMetadataUpdate {
                field_lengths,
                field_spans,
                features,
                token_length,
                file_size_bytes: quality_signals.file_size_bytes,
                file_type,
                quality_signals,
                path,
            },
        }
    }
}
