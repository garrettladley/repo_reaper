//! Evaluation datasets, metrics, and feature export.
//!
//! Judged queries are read from JSON ([`dataset`]), run against an index, and
//! scored ([`metrics`]). The same judgments can be exported as rows for training
//! a ranker ([`features`]).
//!
//! ```
//! use repo_reaper_evaluation::{TestQuery, TestSet, dataset::QueryShape};
//! use repo_reaper_query::AnalyzedQuery;
//! use repo_reaper_ranking::RankingAlgo;
//! # use repo_reaper_index::InvertedIndex;
//! # use repo_reaper_tokenizer::n_gram_transform;
//! # use repo_reaper_tokenizer::Config;
//! # use rust_stemmers::{Algorithm, Stemmer};
//! # let config = Config {
//! #     n_grams: 1,
//! #     stemmer: Stemmer::create(Algorithm::English),
//! #     stop_words: Default::default(),
//! # };
//! let dir = tempfile::tempdir()?;
//! std::fs::write(dir.path().join("parser.rs"), "parse parse")?;
//! std::fs::write(dir.path().join("lexer.rs"), "parse tokens")?;
//! let index = InvertedIndex::new(
//!     dir.path(),
//!     |text| n_gram_transform(text, &config),
//!     Some(dir.path()),
//! );
//!
//! let tests = TestSet {
//!     ranking_algorithm: RankingAlgo::BM25(Default::default()),
//!     queries: vec![TestQuery {
//!         query: AnalyzedQuery::new("tokens", &config),
//!         query_shape: QueryShape::Identifier,
//!         relevant_docs: vec!["lexer.rs".into()],
//!         groundedness_results: vec![],
//!         evidence_span_count: 0,
//!     }],
//!     feedback_expansion: false,
//! };
//! let scores = tests.evaluate(&index, 1);
//! assert_eq!(scores.precision_at_k, 1.0);
//! assert_eq!(scores.recall_at_k, 1.0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

/// Judged queries: the JSON input types and their validated forms.
///
/// ```
/// use repo_reaper_evaluation::dataset::{RawResultData, Relevance, ResultData};
/// use repo_reaper_one_indexed::OneIndexed;
///
/// let raw: RawResultData = serde_json::from_str(
///     r#"{"path": "src/parser.rs", "content": "", "relevant": true, "rank": 1}"#,
/// )?;
/// let judged = ResultData::try_from(raw)?;
/// assert!(matches!(judged.relevance, Relevance::Relevant(rank) if rank == OneIndexed::MIN));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub mod dataset;
/// Errors raised while validating evaluation data.
///
/// ```
/// use repo_reaper_evaluation::error::EvalError;
///
/// assert_eq!(EvalError::MissingRank.to_string(), "relevant result missing rank field");
/// ```
pub mod error;
/// Training rows for learned ranking: per-document features and pairwise
/// preferences, with sinks and sources to store them.
///
/// ```
/// use std::collections::BTreeMap;
/// use repo_reaper_evaluation::features::export_pairwise_preferences;
/// use repo_reaper_one_indexed::OneIndexed;
///
/// let ranks = BTreeMap::from([
///     ("best.rs".into(), OneIndexed::MIN),
///     ("good.rs".into(), OneIndexed::new(2).unwrap()),
/// ]);
/// let pairs = export_pairwise_preferences("q1", &ranks);
/// assert_eq!(pairs.len(), 1);
/// assert_eq!(pairs[0].preferred_doc.to_str(), Some("best.rs"));
/// ```
pub mod features;
/// Retrieval, evidence and token metrics over the top `k` results.
///
/// Relevance is binary: judged ranks do not affect any metric. A ratio whose
/// denominator is zero is reported as 0.0, never NaN.
///
/// ```
/// use repo_reaper_evaluation::metrics::evaluate_query_at_k;
/// use repo_reaper_ranking::Score;
///
/// let ranked = [Score { doc_path: "a.rs".into(), score: 1.0 }];
/// let scores = evaluate_query_at_k(&ranked, &["a.rs".into(), "b.rs".into()], 1);
/// assert_eq!(scores.precision_at_k, 1.0);
/// assert_eq!(scores.recall_at_k, 0.5);
/// ```
pub mod metrics;

pub use dataset::{EvaluationCorpus, EvaluationData, RawEvaluationData};
pub use error::EvalError;
pub use metrics::{Evaluation, EvaluationReport, TestQuery, TestSet};
