//! Ranked and regex search over source trees, behind one dependency.
//!
//! Every item here is defined in a smaller crate and re-exported. Depend on
//! those crates directly to compile less.
//!
//! A ranked search has three steps: build an index, analyze a query with the
//! same [`Config`](config::Config), then rank. [`index`], [`query`] and
//! [`ranking`] cover one step each. [`passages`] narrows a ranked file to a few
//! lines, and [`regex_search`] finds exact matches without a ranked index.
//!
//! # Features
//!
//! - `tree-sitter` (default) parses source files for symbols, imports, comments
//!   and string literals. See [`code_intelligence`].
//! - `tracing` emits spans from indexing and search.
//!
//! # Examples
//!
//! Index a directory and search it. Asking the algorithm for its
//! [`index_mode`](ranking::RankingAlgo::index_mode) builds an index with the
//! fields it scores.
//!
//! ```
//! use std::{collections::HashSet, fs, path::Path};
//!
//! use repo_reaper_core::{
//!     config::Config,
//!     index::{FileSystemIndexCorpus, InvertedIndex},
//!     query::AnalyzedQuery,
//!     ranking::RankingAlgo,
//! };
//! use rust_stemmers::{Algorithm, Stemmer};
//!
//! let repo = tempfile::tempdir()?;
//! fs::write(repo.path().join("auth.rs"), "fn verify_token(token: &str) {}")?;
//! fs::write(repo.path().join("cache.rs"), "fn evict_page(page: usize) {}")?;
//!
//! let config = Config {
//!     n_grams: 1,
//!     stemmer: Stemmer::create(Algorithm::English),
//!     stop_words: HashSet::new(),
//! };
//! let algo = RankingAlgo::Code;
//!
//! // The second argument is stripped from each path before it is stored.
//! let corpus = FileSystemIndexCorpus::new(repo.path(), Some(repo.path()));
//! let built = InvertedIndex::with_mode(&corpus, &config, algo.index_mode());
//! assert_eq!(built.report.indexed_document_count, 2);
//!
//! let query = AnalyzedQuery::new_code_search("verify token", &config);
//! let ranked = algo.rank(&built.index, &query, 10).expect("a term matches");
//! assert_eq!(ranked.0.len(), 1);
//! assert_eq!(ranked.0[0].doc_path, Path::new("auth.rs"));
//! # Ok::<(), std::io::Error>(())
//! ```

/// A one-based source position. For ranked results, see [`evaluation::Rank`].
pub use repo_reaper_one_indexed::OneIndexed;
/// Pick the lines of a ranked file that best answer a query.
///
/// # Examples
///
/// ```
/// use repo_reaper_core::{
///     index::{IndexMode, InvertedIndex},
///     passages::PassageQuery,
///     query::AnalyzedQuery,
///     tokenizer::FieldAnalyzer,
/// };
///
/// # use repo_reaper_core::config::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
/// let source = "fn open() {}\n\n\n\nfn verify_token() {}\n";
/// let index = InvertedIndex::try_from_paths(
///     ["auth.rs".into()].into(),
///     |_| Ok::<_, std::io::Error>(source.to_owned()),
///     &config,
///     IndexMode::Lexical,
///     None,
/// )?;
/// let query = AnalyzedQuery::new_code_search("verify token", &config);
///
/// let passage = PassageQuery::new(&index, &query, &config)
///     .select(source, FieldAnalyzer::Code, 1)
///     .expect("the source is not empty");
/// assert_eq!((passage.start.get(), passage.end.get()), (5, 5));
/// assert_eq!(passage.content, "fn verify_token() {}\n");
/// # Ok::<(), std::io::Error>(())
/// ```
pub use repo_reaper_passages as passages;
/// Turn query text into weighted terms, quoted phrases and an intent.
///
/// # Examples
///
/// ```
/// use repo_reaper_core::query::{AnalyzedQuery, QueryIntent};
///
/// # use repo_reaper_core::config::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
/// let query = AnalyzedQuery::new_code_search("src/auth/token.rs", &config);
/// assert_eq!(query.intent(), QueryIntent::Path);
/// assert!(query.terms().any(|(term, _)| term.0 == "token"));
/// ```
pub use repo_reaper_query as query;

/// Extract symbols, imports, comments and string literals from source.
///
/// [`extract`](code_intelligence::extract) returns `Ok(None)` for a language
/// without a grammar, and for every language when the `tree-sitter` feature is
/// off. Fielded indexing calls it for you.
///
/// # Examples
///
/// ```
/// # #[cfg(feature = "tree-sitter")] {
/// use std::path::Path;
///
/// use repo_reaper_core::{
///     code_intelligence::extract, index::DocumentField, tokenizer::FileType,
/// };
///
/// let source = "struct Packet;";
/// let parsed = extract(FileType::Rust, Path::new("packet.rs"), source)?
///     .expect("Rust has a grammar");
/// let symbol = parsed
///     .features()
///     .iter()
///     .find(|feature| feature.field == DocumentField::Symbol)
///     .expect("the struct is a symbol");
/// let span = symbol.span.expect("parsed features have a span");
/// assert_eq!(symbol.text, "Packet");
/// assert_eq!(&source[span.start..span.end], "Packet");
/// # }
/// # Ok::<(), repo_reaper_core::code_intelligence::CodeIntelligenceError>(())
/// ```
pub mod code_intelligence {
    pub use repo_reaper_code_intelligence::{
        CodeIntelligence, CodeIntelligenceError, compile_language_query, extract,
    };
    pub use repo_reaper_types::{ByteSpan, DocumentFeature, DocumentFeatures};
}

/// Text analysis settings shared by indexing and querying.
///
/// Analyze a query with the same settings as its index. Otherwise the two can
/// disagree on terms, and matches are lost.
///
/// # Examples
///
/// ```
/// use repo_reaper_core::{config::Config, tokenizer::content_tokens};
/// use rust_stemmers::{Algorithm, Stemmer};
///
/// let config = Config {
///     n_grams: 1,
///     stemmer: Stemmer::create(Algorithm::English),
///     stop_words: ["the".to_owned()].into(),
/// };
/// assert_eq!(content_tokens("the tokens", &config), ["token"]);
/// ```
pub mod config {
    pub use repo_reaper_tokenizer::Config;
}

/// Errors from reading an evaluation dataset.
///
/// The other modules export their error types next to the functions that
/// return them.
///
/// # Examples
///
/// ```
/// use repo_reaper_core::{
///     error::EvalError,
///     evaluation::{EvaluationData, RawEvaluationData},
/// };
///
/// # use repo_reaper_core::config::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
/// // Nothing says which files the examples refer to.
/// let raw: RawEvaluationData = serde_json::from_str(r#"{"examples": []}"#)?;
/// let result = EvaluationData::parse(raw, &config);
/// assert!(matches!(result, Err(EvalError::MissingCorpus)));
/// # Ok::<(), serde_json::Error>(())
/// ```
pub mod error {
    pub use repo_reaper_evaluation::EvalError;
}

/// Measure ranking quality against queries with known answers.
///
/// [`EvaluationData`](evaluation::EvaluationData) loads labelled queries and
/// [`TestSet`](evaluation::TestSet) runs them against an index. The formulas are
/// in [`metrics`](evaluation::metrics).
///
/// # Examples
///
/// ```
/// use repo_reaper_core::{evaluation::metrics::evaluate_query_at_k, ranking::Score};
///
/// let ranked = ["cache.rs", "auth.rs"].map(|path| Score {
///     doc_path: path.into(),
///     score: 1.0,
/// });
/// let metrics = evaluate_query_at_k(&ranked, &["auth.rs".into()], 2);
///
/// // The only relevant file is second of two results.
/// assert_eq!(metrics.recall_at_k, 1.0);
/// assert_eq!(metrics.precision_at_k, 0.5);
/// assert_eq!(metrics.mean_reciprocal_rank, 0.5);
/// ```
pub mod evaluation {
    pub use repo_reaper_evaluation::{
        Evaluation, EvaluationCorpus, EvaluationData, EvaluationReport, Rank, RawEvaluationData,
        TestQuery, TestSet, dataset, metrics,
    };
}

/// Build, update, inspect and persist an inverted index.
///
/// - [`FileSystemIndexCorpus`](index::FileSystemIndexCorpus) chooses the files.
///   Implement [`IndexCorpus`](index::IndexCorpus) to index anything else.
/// - [`InvertedIndex`](index::InvertedIndex) maps terms to documents, and
///   [`SearchEngine`](index::SearchEngine) shares one between threads.
/// - [`snapshot`](index::snapshot) saves a complete index, and
///   [`event_log`](index::event_log) records the file changes made since.
/// - [`inverted_file`](index::inverted_file) exports compressed term frequencies.
///
/// # Examples
///
/// ```
/// use std::{fs, path::Path};
///
/// use repo_reaper_core::{
///     index::{InvertedIndex, Term},
///     tokenizer::n_gram_transform,
/// };
///
/// # use repo_reaper_core::config::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
/// let repo = tempfile::tempdir()?;
/// fs::write(repo.path().join("a.txt"), "token token miss")?;
/// fs::write(repo.path().join("b.txt"), "token hit")?;
///
/// let index = InvertedIndex::new(
///     repo.path(),
///     |text| n_gram_transform(text, &config),
///     Some(repo.path()),
/// );
/// let token = Term("token".to_owned());
/// assert_eq!(index.num_docs(), 2);
/// assert_eq!(index.doc_freq(&token), 2);
/// assert_eq!(index.collection_frequency(&token), 3);
///
/// let a = index.doc_id(Path::new("a.txt")).expect("a.txt is indexed");
/// let postings = index.get_postings(&token).expect("token is indexed");
/// assert_eq!(postings.get(&a).map(|entry| entry.term_freq()), Some(2));
/// # Ok::<(), std::io::Error>(())
/// ```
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

    /// Document metadata, keyed by path and by a compact ID.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_core::index::document_registry::{
    ///     DocId, DocumentCatalog, DocumentRegistry,
    /// };
    ///
    /// let mut registry = DocumentRegistry::new();
    /// let a = registry.insert_or_update("a.rs".into(), 10, 64);
    /// let b = registry.insert_or_update("b.rs".into(), 30, 128);
    /// assert_eq!((a, b), (DocId::from_u32(0), DocId::from_u32(1)));
    /// assert_eq!(registry.avg_doc_length(), 20.0);
    ///
    /// // A known path keeps its ID, and a removed ID is not reused.
    /// assert_eq!(registry.insert_or_update("a.rs".into(), 12, 70), a);
    /// registry.remove(Path::new("b.rs"));
    /// let c = registry.insert_or_update("c.rs".into(), 5, 32);
    /// assert_eq!(c, DocId::from_u32(2));
    /// ```
    pub mod document_registry {
        pub use repo_reaper_documents::document_registry::*;
        pub use repo_reaper_types::DocId;
    }

    /// One index shared between searching and updating threads.
    ///
    /// Searches run concurrently. An update waits for them and blocks new ones.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::fs;
    ///
    /// use repo_reaper_core::{
    ///     index::{InvertedIndex, engine::SearchEngine},
    ///     query::AnalyzedQuery,
    ///     ranking::{BM25HyperParams, RankingAlgo},
    ///     tokenizer::n_gram_transform,
    /// };
    ///
    /// # use repo_reaper_core::config::Config;
    /// # use rust_stemmers::{Algorithm, Stemmer};
    /// # let config = Config {
    /// #     n_grams: 1,
    /// #     stemmer: Stemmer::create(Algorithm::English),
    /// #     stop_words: Default::default(),
    /// # };
    /// let repo = tempfile::tempdir()?;
    /// let file = repo.path().join("a.txt");
    /// fs::write(&file, "cache")?;
    ///
    /// let transform = |text: &str| n_gram_transform(text, &config);
    /// let engine = SearchEngine::new(InvertedIndex::new(repo.path(), transform, None));
    /// let reader = engine.clone();
    ///
    /// fs::write(&file, "queue")?;
    /// engine.update(&file, &transform, &config, false)?;
    ///
    /// // Clones share the index, so the reader sees the new contents.
    /// let algo = RankingAlgo::BM25(BM25HyperParams::default());
    /// let search = |text| reader.search(&algo, &AnalyzedQuery::new(text, &config), 10);
    /// assert_eq!(search("cache")?, None);
    /// assert_eq!(search("queue")?.map(|hits| hits.0.len()), Some(1));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub mod engine {
        pub use repo_reaper_engine::{SearchEngine, SearchEngineError};
    }

    /// The parts of a document that are indexed and weighted separately.
    ///
    /// # Examples
    ///
    /// ```
    /// use repo_reaper_core::index::field::DocumentField;
    ///
    /// assert_eq!(DocumentField::ALL.len(), 10);
    /// assert_eq!(DocumentField::Symbol.to_string(), "symbols");
    /// ```
    pub mod field {
        pub use repo_reaper_types::DocumentField;
    }

    /// The index, its build report and its corpus statistics.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::fs;
    ///
    /// use repo_reaper_core::{
    ///     index::inverted_index::InvertedIndex, tokenizer::n_gram_transform,
    /// };
    ///
    /// # use repo_reaper_core::config::Config;
    /// # use rust_stemmers::{Algorithm, Stemmer};
    /// # let config = Config {
    /// #     n_grams: 1,
    /// #     stemmer: Stemmer::create(Algorithm::English),
    /// #     stop_words: Default::default(),
    /// # };
    /// let repo = tempfile::tempdir()?;
    /// fs::write(repo.path().join("a.txt"), "token token miss")?;
    /// fs::write(repo.path().join("b.txt"), "token hit")?;
    ///
    /// let transform = |text: &str| n_gram_transform(text, &config);
    /// let built = InvertedIndex::build(repo.path(), transform, None);
    /// assert_eq!(built.report.indexed_document_count, 2);
    /// assert_eq!(built.report.skipped_document_count(), 0);
    ///
    /// let stats = built.index.corpus_stats(1);
    /// assert_eq!(stats.total_token_count, 5);
    /// assert_eq!(stats.vocabulary_size, 3);
    /// assert_eq!(stats.high_frequency_terms[0].term, "token");
    /// assert_eq!(stats.high_frequency_terms[0].collection_frequency, 3);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub mod inverted_index {
        pub use repo_reaper_corpus::IndexBuildReport;
        pub use repo_reaper_index::{
            CorpusStats, IndexBuildResult, InvertedIndex, PostingOverlay, TermFrequencySummary,
        };
        pub use repo_reaper_position_kernel::PositionList;
        pub use repo_reaper_postings::TermDocument;
        pub use repo_reaper_reader::IndexMode;
    }

    /// The interface a ranking algorithm reads an index through.
    ///
    /// Write scoring code against [`RankedIndexReader`] and it works on any index
    /// that implements the trait, not only [`InvertedIndex`].
    ///
    /// # Examples
    ///
    /// ```
    /// use repo_reaper_core::{
    ///     index::{
    ///         IndexMode, InvertedIndex, Term,
    ///         reader::{PostingList, RankedIndexReader},
    ///     },
    /// };
    ///
    /// /// The fraction of documents that contain `word`.
    /// fn coverage(index: &impl RankedIndexReader, word: &str) -> f64 {
    ///     let term = Term(word.to_owned());
    ///     let matches = index.postings(&term).map_or(0, |list| list.len());
    ///     matches as f64 / index.num_docs() as f64
    /// }
    ///
    /// # use repo_reaper_core::config::Config;
    /// # use rust_stemmers::{Algorithm, Stemmer};
    /// # let config = Config {
    /// #     n_grams: 1,
    /// #     stemmer: Stemmer::create(Algorithm::English),
    /// #     stop_words: Default::default(),
    /// # };
    /// let index = InvertedIndex::try_from_paths(
    ///     ["token.txt".into(), "queue.txt".into()].into(),
    ///     |path| Ok::<_, std::io::Error>(path.display().to_string()),
    ///     &config,
    ///     IndexMode::Plain,
    ///     None,
    /// )?;
    /// assert_eq!(coverage(&index, "token"), 0.5);
    /// assert_eq!(coverage(&index, "missing"), 0.0);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub mod reader {
        pub use repo_reaper_postings::{
            BTreePostingIter, OwnedPostingIter, OwnedPostingList, PostingList,
        };
        pub use repo_reaper_reader::RankedIndexReader;
    }

    /// The key of a posting list.
    ///
    /// # Examples
    ///
    /// A map keyed by [`Term`] can be searched with a `&str`.
    ///
    /// ```
    /// use std::collections::HashMap;
    ///
    /// use repo_reaper_core::index::term::Term;
    ///
    /// let counts = HashMap::from([(Term("cache".to_owned()), 3)]);
    /// assert_eq!(counts.get("cache"), Some(&3));
    /// ```
    pub mod term {
        pub use repo_reaper_types::Term;
    }
}

/// Score documents against a query and explain the scores.
///
/// [`RankingAlgo`](ranking::RankingAlgo) selects an algorithm by value or by
/// name. [`features`](ranking::features) exports its scores as training data.
///
/// # Examples
///
/// ```
/// use repo_reaper_core::{
///     index::{IndexMode, InvertedIndex},
///     query::AnalyzedQuery,
///     ranking::RankingAlgo,
/// };
///
/// # use repo_reaper_core::config::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
/// let index = InvertedIndex::try_from_paths(
///     ["a.txt".into(), "b.txt".into()].into(),
///     |path| {
///         let text = if path.starts_with("a.txt") { "queue hit" } else { "queue queue miss" };
///         Ok::<_, std::io::Error>(text.to_owned())
///     },
///     &config,
///     IndexMode::Plain,
///     None,
/// )?;
///
/// let algo: RankingAlgo = "bm25".parse()?;
/// let query = AnalyzedQuery::new("queue", &config);
/// let ranked = algo.rank(&index, &query, 10).expect("both files match");
///
/// // The second mention outweighs the penalty for a longer file.
/// let paths: Vec<_> = ranked.0.iter().map(|hit| hit.doc_path.to_str()).collect();
/// assert_eq!(paths, [Some("b.txt"), Some("a.txt")]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub mod ranking {
    pub use repo_reaper_evaluation::features;
    pub use repo_reaper_ranking::*;
}

/// Find exact regex matches in a directory.
///
/// # Examples
///
/// ```
/// use std::fs;
///
/// use repo_reaper_core::{OneIndexed, regex_search::RegexSearchEngine};
///
/// let repo = tempfile::tempdir()?;
/// fs::write(repo.path().join("auth.rs"), "// auth\nfn verify_token() {}\n")?;
///
/// let hits = RegexSearchEngine::new(repo.path()).search(r"verify_\w+")?;
/// assert_eq!(hits.len(), 1);
/// assert_eq!(hits[0].matched_text, "verify_token");
/// let line = OneIndexed::new(2).unwrap();
/// assert_eq!(hits[0].line_range, line..=line);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub use repo_reaper_regex_search as regex_search;

/// Split text and identifiers into index terms.
///
/// # Examples
///
/// ```
/// use repo_reaper_core::tokenizer::tokenize_identifier;
///
/// let tokens = tokenize_identifier("readPacket_count").expect("it has letters");
/// assert_eq!(tokens.exact, "readpacket_count");
/// assert_eq!(tokens.compound, "readpacketcount");
/// assert_eq!(tokens.parts, ["read", "packet", "count"]);
/// ```
pub mod tokenizer {
    pub use repo_reaper_tokenizer::{
        AnalyzerProfile, FieldAnalyzer, IdentifierTokens, content_tokens, identifier,
        identifier_token_stream, n_gram_transform, pipeline, tokenize_identifier,
    };
    pub use repo_reaper_types::{AnalyzerField, FileType};

    /// Choose how to tokenize each field of a file.
    ///
    /// Prose is stemmed and filtered by stop words. Code is split at identifier
    /// boundaries and keeps its word forms.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_core::tokenizer::analyzer::{AnalyzerField, AnalyzerProfile};
    ///
    /// # use repo_reaper_core::config::Config;
    /// # use rust_stemmers::{Algorithm, Stemmer};
    /// # let config = Config {
    /// #     n_grams: 1,
    /// #     stemmer: Stemmer::create(Algorithm::English),
    /// #     stop_words: Default::default(),
    /// # };
    /// let analyze = |path: &str| {
    ///     AnalyzerProfile::for_path(Path::new(path)).analyze(
    ///         AnalyzerField::Content,
    ///         "parsing tokens",
    ///         &config,
    ///     )
    /// };
    /// assert_eq!(analyze("parser.rs"), ["parsing", "tokens"]);
    /// assert_eq!(analyze("parser.md"), ["pars", "token"]);
    /// ```
    pub mod analyzer {
        pub use repo_reaper_tokenizer::analyzer::*;
        pub use repo_reaper_types::{AnalyzerField, FileType};
    }
}
