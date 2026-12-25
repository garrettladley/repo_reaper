/// Why evaluation data could not be used.
///
/// ```
/// use repo_reaper_evaluation::{EvalError, EvaluationData, RawEvaluationData};
/// # use repo_reaper_tokenizer::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
///
/// // No local_root, and no repo with a commit.
/// let raw: RawEvaluationData = serde_json::from_str(r#"{"examples": []}"#)?;
/// let result = EvaluationData::parse(raw, &config);
/// assert!(matches!(result, Err(EvalError::MissingCorpus)));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, thiserror::Error)]
pub enum EvalError {
    /// The JSON is malformed or has the wrong shape. This crate never returns
    /// it: callers deserialize [`RawEvaluationData`](crate::RawEvaluationData)
    /// themselves and can wrap the failure here.
    #[error("failed to parse evaluation data")]
    Parse(#[source] serde_json::Error),
    /// The data names no corpus: `local_root` is absent, or only one of
    /// `commit` and `repo`/`repo_path` is present.
    #[error("evaluation data must provide local_root, or commit with repo/repo_path")]
    MissingCorpus,
    /// A result is marked relevant but has no `rank`.
    #[error("relevant result missing rank field")]
    MissingRank,
}
