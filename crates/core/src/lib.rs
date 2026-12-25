//! Re-exports of the search crates.

pub use repo_reaper_passages as passages;
pub use repo_reaper_query as query;

pub mod code_intelligence {
    pub use repo_reaper_code_intelligence::{
        CodeIntelligence, CodeIntelligenceError, compile_language_query, extract,
    };
    pub use repo_reaper_types::{ByteSpan, DocumentFeature, DocumentFeatures};
}

pub mod config {
    pub use repo_reaper_tokenizer::Config;
}

pub mod error {
    pub use repo_reaper_evaluation::EvalError;
}

pub mod evaluation {
    pub use repo_reaper_evaluation::{
        Evaluation, EvaluationCorpus, EvaluationData, EvaluationReport, RawEvaluationData,
        TestQuery, TestSet, dataset, metrics,
    };
}

pub mod index {
    pub use repo_reaper_corpus::{
        self as corpus, FileSystemIndexCorpus, IndexBuildReport, IndexCorpus, IndexCorpusDocument,
        IndexCorpusScan, IndexSkipReason, SkippedDocument,
    };
    pub use repo_reaper_documents::{
        DocumentCatalog, DocumentMetadata, DocumentMetadataUpdate, DocumentRegistry, FieldLengths,
        FieldSpan, StaticQualitySignals, quality,
    };
    pub use repo_reaper_engine::{SearchEngine, SearchEngineError};
    pub use repo_reaper_event_log::{self as event_log, IndexEvent};
    pub use repo_reaper_index::{
        CorpusStats, IndexBuildResult, InvertedIndex, TermFrequencySummary,
    };
    pub use repo_reaper_inverted_file::{self as inverted_file, compression, skips};
    pub use repo_reaper_position_kernel::{PositionList, PositionSlice};
    pub use repo_reaper_postings::{OwnedPostingList, PostingList, TermDocument};
    pub use repo_reaper_reader::{IndexMode, RankedIndexReader};
    pub use repo_reaper_snapshot as snapshot;
    pub use repo_reaper_types::{DocId, DocumentField, Term};

    pub mod document_registry {
        pub use repo_reaper_documents::document_registry::*;
        pub use repo_reaper_types::DocId;
    }

    pub mod engine {
        pub use repo_reaper_engine::{SearchEngine, SearchEngineError};
    }

    pub mod field {
        pub use repo_reaper_types::DocumentField;
    }

    pub mod inverted_index {
        pub use repo_reaper_corpus::IndexBuildReport;
        pub use repo_reaper_index::{
            CorpusStats, IndexBuildResult, InvertedIndex, PostingOverlay, TermFrequencySummary,
        };
        pub use repo_reaper_position_kernel::PositionList;
        pub use repo_reaper_postings::TermDocument;
        pub use repo_reaper_reader::IndexMode;
    }

    pub mod reader {
        pub use repo_reaper_postings::{
            BTreePostingIter, OwnedPostingIter, OwnedPostingList, PostingList,
        };
        pub use repo_reaper_reader::RankedIndexReader;
    }

    pub mod term {
        pub use repo_reaper_types::Term;
    }
}

pub mod ranking {
    pub use repo_reaper_evaluation::features;
    pub use repo_reaper_ranking::*;
}

pub use repo_reaper_regex_search as regex_search;

pub mod tokenizer {
    pub use repo_reaper_tokenizer::{
        AnalyzerProfile, FieldAnalyzer, IdentifierTokens, content_tokens, identifier,
        identifier_token_stream, n_gram_transform, pipeline, tokenize_identifier,
    };
    pub use repo_reaper_types::{AnalyzerField, FileType};

    pub mod analyzer {
        pub use repo_reaper_tokenizer::analyzer::*;
        pub use repo_reaper_types::{AnalyzerField, FileType};
    }
}
