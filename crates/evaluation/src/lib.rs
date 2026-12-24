//! Evaluation datasets, metrics, and feature export.

pub mod dataset;
pub mod error;
pub mod features;
pub mod metrics;

pub use dataset::{EvaluationCorpus, EvaluationData, RawEvaluationData};
pub use error::EvalError;
pub use metrics::{Evaluation, EvaluationReport, TestQuery, TestSet};
