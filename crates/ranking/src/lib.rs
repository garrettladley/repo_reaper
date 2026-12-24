//! Ranking algorithms and score explanations.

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
