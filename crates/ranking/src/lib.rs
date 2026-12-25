//! Ranking algorithms and score explanations.
//!
//! Pick a [`RankingAlgo`], build an index in its [`RankingAlgo::index_mode`], analyze the query, then call
//! [`RankingAlgo::rank`]. [`RankingAlgo::rank_with_explanations`] also reports where each score came from.
//! Rankers only need a [`RankedIndexReader`](repo_reaper_reader::RankedIndexReader), so any index that
//! implements it will do.
//!
//! ```
//! use std::path::Path;
//!
//! use repo_reaper_corpus::FileSystemIndexCorpus;
//! use repo_reaper_index::InvertedIndex;
//! use repo_reaper_query::AnalyzedQuery;
//! use repo_reaper_ranking::RankingAlgo;
//! use repo_reaper_tokenizer::Config;
//! use rust_stemmers::{Algorithm, Stemmer};
//!
//! let dir = tempfile::tempdir()?;
//! std::fs::write(dir.path().join("token.rs"), "fn parse_token() {}")?;
//! std::fs::write(dir.path().join("lock.rs"), "fn acquire_lock() {}")?;
//!
//! let config = Config {
//!     n_grams: 1,
//!     stemmer: Stemmer::create(Algorithm::English),
//!     stop_words: Default::default(),
//! };
//! let algo = RankingAlgo::Code;
//! let corpus = FileSystemIndexCorpus::new(dir.path(), Some(dir.path()));
//! let index = InvertedIndex::with_mode(&corpus, &config, algo.index_mode()).index;
//!
//! let query = AnalyzedQuery::new_code_search("parse_token", &config);
//! let hits = algo.rank(&index, &query, 10).expect("one file matches");
//! assert_eq!(hits.0.len(), 1);
//! assert_eq!(hits.0[0].doc_path, Path::new("token.rs"));
//! # Ok::<(), std::io::Error>(())
//! ```

mod accumulator;
pub mod bm25;
pub mod bm25f;
mod code;
pub mod cosine_similarity;
pub mod explanation;
pub mod feedback;
pub mod proximity;
pub mod query_likelihood;
pub mod scorer;
mod selection;
pub mod tf_idf;

pub use accumulator::ScoreAccumulator;
pub use bm25::{BM25, BM25HyperParams};
pub use bm25f::{BM25F, BM25FHyperParams};
pub use code::{MAX_TERMS as MAX_PASSAGE_TERMS, passage_terms};
pub use cosine_similarity::CosineSimilarity;
pub use explanation::{
    FieldContribution, ScoreExplanation, ScoreWithExplanation, ScoredWithExplanations,
    StaticQualityContribution, TermExplanation,
};
pub use proximity::ProximityConfig;
pub use query_likelihood::{QueryLikelihood, QueryLikelihoodParams, QueryLikelihoodSmoothing};
pub use scorer::{RankingAlgo, RankingAlgorithm, Score, Scored, Scorer};
pub use tf_idf::TFIDF;
