use std::{fmt, path::PathBuf};

use repo_reaper_query::AnalyzedQuery;
use repo_reaper_ranking::RankingAlgo;

use super::{GroundednessEvaluation, TokenEfficiencyEvaluation};
use crate::dataset::{EvidenceSpan, QueryShape};

/// Judged queries and the ranking algorithm to test on them.
///
/// ```
/// use repo_reaper_evaluation::{TestQuery, TestSet, dataset::QueryShape};
/// use repo_reaper_query::AnalyzedQuery;
/// use repo_reaper_ranking::RankingAlgo;
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_tokenizer::n_gram_transform;
/// # use repo_reaper_tokenizer::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
/// let dir = tempfile::tempdir()?;
/// std::fs::write(dir.path().join("parser.rs"), "parse parse")?;
/// std::fs::write(dir.path().join("lexer.rs"), "parse tokens")?;
/// let index = InvertedIndex::new(
///     dir.path(),
///     |text| n_gram_transform(text, &config),
///     Some(dir.path()),
/// );
///
/// let tests = TestSet {
///     ranking_algorithm: RankingAlgo::TFIDF,
///     queries: vec![TestQuery {
///         query: AnalyzedQuery::new("tokens", &config),
///         query_shape: QueryShape::Identifier,
///         relevant_docs: vec!["lexer.rs".into()],
///         groundedness_results: vec![],
///         evidence_span_count: 0,
///     }],
///     feedback_expansion: false,
/// };
/// assert_eq!(tests.evaluate(&index, 5).mean_reciprocal_rank, 1.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct TestSet {
    /// Algorithm that ranks every query. The index must be built in the mode it
    /// needs.
    pub ranking_algorithm: RankingAlgo,
    /// Queries to run. Each counts once in the averages.
    pub queries: Vec<TestQuery>,
    /// Whether to rank twice, adding up to six terms from the top three results
    /// (fewer if `top_n` is smaller) to the query for the second pass.
    pub feedback_expansion: bool,
}

/// One query with the judgments needed to score it.
///
/// The three judgment fields are independent, and nothing checks that they agree.
///
/// ```
/// use repo_reaper_evaluation::dataset::{EvidenceSpan, QueryShape};
/// use repo_reaper_evaluation::metrics::{GroundednessResult, TestQuery};
/// use repo_reaper_one_indexed::OneIndexed;
/// use repo_reaper_query::AnalyzedQuery;
/// # use repo_reaper_tokenizer::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
///
/// let evidence = vec![EvidenceSpan {
///     start_line: OneIndexed::MIN,
///     end_line: OneIndexed::MIN,
///     snippet: "fn parse()".into(),
/// }];
/// let query = TestQuery {
///     query: AnalyzedQuery::new("parse", &config),
///     query_shape: QueryShape::Identifier,
///     relevant_docs: vec!["parser.rs".into()],
///     evidence_span_count: evidence.len(),
///     groundedness_results: vec![GroundednessResult {
///         path: "parser.rs".into(),
///         relevant: true,
///         evidence,
///     }],
/// };
/// assert_eq!(query.query.original_text(), "parse");
/// assert_eq!(query.evidence_span_count, 1);
/// ```
pub struct TestQuery {
    /// Analyzed query to rank with. It must be analyzed as the index was.
    pub query: AnalyzedQuery,
    /// Kind of query, which decides the slice it is averaged in.
    pub query_shape: QueryShape,
    /// Files that answer the query, used for the [`Evaluation`] metrics. Order
    /// does not affect scores.
    pub relevant_docs: Vec<PathBuf>,
    /// Judged files with their evidence, used for groundedness and token
    /// efficiency.
    pub groundedness_results: Vec<GroundednessResult>,
    /// Number of evidence spans across all judged files. It only feeds the
    /// totals in [`EvidenceReport`].
    pub evidence_span_count: usize,
}

/// Judged evidence of one file for one query.
///
/// ```
/// use repo_reaper_evaluation::dataset::EvidenceSpan;
/// use repo_reaper_evaluation::metrics::{GroundednessResult, evaluate_groundedness_at_k};
/// use repo_reaper_one_indexed::OneIndexed;
/// use repo_reaper_ranking::Score;
///
/// let judged = GroundednessResult {
///     path: "parser.rs".into(),
///     relevant: true,
///     evidence: vec![EvidenceSpan {
///         start_line: OneIndexed::new(4).unwrap(),
///         end_line: OneIndexed::new(9).unwrap(),
///         snippet: "fn parse()".into(),
///     }],
/// };
/// let ranked = [Score { doc_path: "parser.rs".into(), score: 1.0 }];
/// assert_eq!(evaluate_groundedness_at_k(&ranked, &[judged], 1).matching_evidence, 1);
/// ```
pub struct GroundednessResult {
    /// File path as it appears in the index.
    pub path: PathBuf,
    /// Whether the file answers the query. Spans of non-relevant files count against
    /// precision when retrieved.
    pub relevant: bool,
    /// Spans that support the judgment. May be empty.
    pub evidence: Vec<EvidenceSpan>,
}

/// File retrieval scores at a rank cutoff, for one query or averaged over many.
///
/// Every metric runs from 0 to 1, higher being better. Below, a hit is a distinct
/// relevant file in the first `k` results, and *R* is the number of distinct
/// relevant files. An average holds the mean of the per-query values.
///
/// ```
/// use repo_reaper_evaluation::Evaluation;
///
/// let scores = Evaluation { precision_at_k: 0.25, ..Evaluation::zero(4) };
/// let text = scores.to_string();
/// assert_eq!(text.lines().next(), Some("P@4: 0.2500"));
/// assert_eq!(text.lines().last(), Some("NDCG@4: 0.0000"));
/// ```
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct Evaluation {
    /// Rank cutoff. In an average, the largest cutoff of its inputs.
    pub k: usize,
    /// Hits divided by `k`, even when fewer than `k` files were returned. With
    /// fewer than `k` relevant files it cannot reach 1.
    pub precision_at_k: f64,
    /// Hits divided by *R*. With more than `k` relevant files it cannot reach 1.
    pub recall_at_k: f64,
    /// Harmonic mean of precision and recall, `2 * hits / (k + R)`. In an
    /// average it is the mean of per-query harmonic means, not the harmonic
    /// mean of the averages. Absent in legacy reports, where it reads as 0.0.
    #[serde(default)]
    pub f1_at_k: f64,
    /// Average precision for one query: the precision at the rank of each hit,
    /// summed and divided by *R*. Relevant files that were missed add zero. An
    /// average over queries is MAP.
    pub mean_average_precision: f64,
    /// One divided by the 1-based rank of the first hit, or 0.0 with no hit. An
    /// average over queries is MRR.
    pub mean_reciprocal_rank: f64,
    /// Gain of the hits divided by the best gain possible at `k`. A hit at
    /// 1-based rank `r` gains `1 / log2(r + 1)`, and the best case puts
    /// `min(k, R)` hits first. All hits are worth the same.
    pub normalized_discounted_cumulative_gain: f64,
}

impl Evaluation {
    /// Returns an evaluation at cutoff `k` with every metric at 0.0.
    ///
    /// ```
    /// use repo_reaper_evaluation::Evaluation;
    ///
    /// let empty = Evaluation::zero(10);
    /// assert_eq!(empty.k, 10);
    /// assert_eq!(empty.mean_average_precision, 0.0);
    /// ```
    pub fn zero(k: usize) -> Self {
        Evaluation {
            k,
            precision_at_k: 0.0,
            recall_at_k: 0.0,
            f1_at_k: 0.0,
            mean_average_precision: 0.0,
            mean_reciprocal_rank: 0.0,
            normalized_discounted_cumulative_gain: 0.0,
        }
    }
}

impl Default for Evaluation {
    fn default() -> Self {
        Self::zero(0)
    }
}

/// Which kind of metric matters most for a query shape.
///
/// It is a label for readers. All metrics are computed whichever family applies.
///
/// ```
/// use repo_reaper_evaluation::metrics::MetricFamily;
///
/// assert_eq!(MetricFamily::TopDocument.to_string(), "top_document");
/// assert_eq!(serde_json::to_value(MetricFamily::TopDocument)?, "top_document");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, serde::Deserialize, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MetricFamily {
    /// Several files may answer, so favour recall, MAP and NDCG.
    ManyRelevantDocuments,
    /// One file is wanted, so favour MRR.
    TopDocument,
}

impl fmt::Display for MetricFamily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MetricFamily::ManyRelevantDocuments => write!(f, "many_relevant_documents"),
            MetricFamily::TopDocument => write!(f, "top_document"),
        }
    }
}

impl QueryShape {
    /// Returns `ManyRelevantDocuments` for `Conceptual` and `TopDocument` for
    /// every other shape.
    ///
    /// ```
    /// use repo_reaper_evaluation::{dataset::QueryShape, metrics::MetricFamily};
    ///
    /// assert_eq!(QueryShape::Conceptual.metric_family(), MetricFamily::ManyRelevantDocuments);
    /// assert_eq!(QueryShape::Path.metric_family(), MetricFamily::TopDocument);
    /// ```
    pub fn metric_family(self) -> MetricFamily {
        match self {
            QueryShape::Conceptual => MetricFamily::ManyRelevantDocuments,
            QueryShape::Configuration
            | QueryShape::ErrorMessage
            | QueryShape::Identifier
            | QueryShape::Navigational
            | QueryShape::Path
            | QueryShape::Regex
            | QueryShape::TestFinding => MetricFamily::TopDocument,
        }
    }
}

impl fmt::Display for QueryShape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QueryShape::Conceptual => write!(f, "conceptual"),
            QueryShape::Configuration => write!(f, "configuration"),
            QueryShape::ErrorMessage => write!(f, "error_message"),
            QueryShape::Identifier => write!(f, "identifier"),
            QueryShape::Navigational => write!(f, "navigational"),
            QueryShape::Path => write!(f, "path"),
            QueryShape::Regex => write!(f, "regex"),
            QueryShape::TestFinding => write!(f, "test_finding"),
        }
    }
}

/// Scores averaged over the queries of one shape.
///
/// In JSON the metrics sit beside the other fields instead of under `metrics`.
///
/// ```
/// use repo_reaper_evaluation::{Evaluation, dataset::QueryShape, metrics::EvaluationSlice};
///
/// let slice = EvaluationSlice {
///     query_shape: QueryShape::Path,
///     metric_family: QueryShape::Path.metric_family(),
///     query_count: 3,
///     metrics: Evaluation { recall_at_k: 0.5, ..Evaluation::zero(10) },
/// };
/// let json = serde_json::to_value(&slice)?;
/// assert_eq!(json["query_shape"], "path");
/// assert_eq!(json["recall_at_k"], 0.5);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct EvaluationSlice {
    /// Shape shared by the queries.
    pub query_shape: QueryShape,
    /// Family of `query_shape`, repeated for readers of the report.
    pub metric_family: MetricFamily,
    /// Number of queries averaged. At least 1 in a generated report.
    pub query_count: usize,
    /// Mean over these queries only.
    #[serde(flatten)]
    pub metrics: Evaluation,
}

/// Everything measured by [`TestSet::evaluate_report`].
///
/// ```
/// use repo_reaper_evaluation::{EvaluationReport, TestSet};
/// use repo_reaper_ranking::RankingAlgo;
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_tokenizer::n_gram_transform;
/// # use repo_reaper_tokenizer::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
/// let dir = tempfile::tempdir()?;
/// std::fs::write(dir.path().join("parser.rs"), "parse parse")?;
/// std::fs::write(dir.path().join("lexer.rs"), "parse tokens")?;
/// let index = InvertedIndex::new(
///     dir.path(),
///     |text| n_gram_transform(text, &config),
///     Some(dir.path()),
/// );
///
/// let tests = TestSet {
///     ranking_algorithm: RankingAlgo::TFIDF,
///     queries: vec![],
///     feedback_expansion: false,
/// };
/// let report = tests.evaluate_report(&index, 10);
/// let json = serde_json::to_string(&report)?;
/// let restored: EvaluationReport = serde_json::from_str(&json)?;
/// assert!(restored.file_retrieval.queries.is_empty());
/// assert_eq!(restored.evidence.status.to_string(), "scored");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct EvaluationReport {
    /// Whether the right files were found.
    pub file_retrieval: FileRetrievalReport,
    /// Whether the files found hold the judged evidence, and at what size.
    pub evidence: EvidenceReport,
}

/// File retrieval scores overall, by query shape and by query.
///
/// In JSON the overall metrics sit beside `slices` and `queries`.
///
/// ```
/// use repo_reaper_evaluation::{Evaluation, metrics::FileRetrievalReport};
///
/// let report = FileRetrievalReport {
///     aggregate: Evaluation { precision_at_k: 0.5, ..Evaluation::zero(10) },
///     slices: vec![],
///     queries: vec![],
/// };
/// let json = serde_json::to_value(&report)?;
/// assert_eq!(json["precision_at_k"], 0.5);
/// assert!(json.get("aggregate").is_none());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct FileRetrievalReport {
    /// Mean over all queries, not over slices.
    #[serde(flatten)]
    pub aggregate: Evaluation,
    /// One entry for each shape that has queries, in [`QueryShape`] order. Empty
    /// when absent from older reports.
    #[serde(default)]
    pub slices: Vec<EvaluationSlice>,
    /// One entry per query, in input order. Empty when absent from older
    /// reports.
    #[serde(default)]
    pub queries: Vec<QueryEvaluation>,
}

/// Scores and retrieved files of one query.
///
/// ```
/// use repo_reaper_evaluation::{Evaluation, dataset::QueryShape, metrics::QueryEvaluation};
///
/// let query = QueryEvaluation {
///     query: "parse".into(),
///     query_shape: QueryShape::Identifier,
///     metrics: Evaluation::zero(10),
///     relevant_docs: vec!["parser.rs".into(), "lexer.rs".into()],
///     retrieved_docs: vec!["lexer.rs".into()],
///     token_efficiency: Default::default(),
/// };
/// let missed: Vec<_> =
///     query.relevant_docs.iter().filter(|doc| !query.retrieved_docs.contains(doc)).collect();
/// assert_eq!(missed, ["parser.rs"]);
/// ```
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct QueryEvaluation {
    /// Query text before analysis.
    pub query: String,
    /// Kind of query, which decides the slice it is averaged in.
    pub query_shape: QueryShape,
    /// Retrieval scores of this query alone, so the two "mean" metrics are its
    /// average precision and reciprocal rank.
    pub metrics: Evaluation,
    /// Files judged relevant, copied from [`TestQuery::relevant_docs`].
    pub relevant_docs: Vec<PathBuf>,
    /// Files returned, best first. At most `top_n`, and empty when nothing
    /// matched.
    pub retrieved_docs: Vec<PathBuf>,
    /// Bytes returned and evidence density of this query. All zero when absent
    /// from older reports.
    #[serde(default)]
    pub token_efficiency: TokenEfficiencyEvaluation,
}

/// Evidence scores over all queries.
///
/// ```
/// use repo_reaper_evaluation::metrics::{EvidenceReport, EvidenceReportStatus};
///
/// // Reports written before evidence was scored lack the last two fields.
/// let report: EvidenceReport = serde_json::from_str(
///     r#"{"status": "not_scored", "queries_with_evidence": 2, "total_evidence_spans": 5}"#,
/// )?;
/// assert!(matches!(report.status, EvidenceReportStatus::NotScored));
/// assert_eq!(report.total_evidence_spans, 5);
/// assert_eq!(report.groundedness.expected_evidence, 0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct EvidenceReport {
    /// Whether the scores below were measured or are only placeholders.
    pub status: EvidenceReportStatus,
    /// Queries with at least one judged span, for relevant files or not.
    pub queries_with_evidence: usize,
    /// Judged spans over all queries, for relevant files or not. Repeats count,
    /// so it can exceed `groundedness.expected_evidence`.
    pub total_evidence_spans: usize,
    /// Evidence counts summed over all queries, with ratios of the sums.
    #[serde(default)]
    pub groundedness: GroundednessEvaluation,
    /// Byte counts summed over all queries, with the ratio of the sums.
    #[serde(default)]
    pub token_efficiency: TokenEfficiencyEvaluation,
}

/// Whether evidence was scored, written in snake case in JSON.
///
/// ```
/// use repo_reaper_evaluation::metrics::EvidenceReportStatus;
///
/// assert_eq!(EvidenceReportStatus::Scored.to_string(), "scored");
/// assert_eq!(serde_json::to_value(EvidenceReportStatus::NotScored)?, "not_scored");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceReportStatus {
    /// Evidence was not measured. Nothing in this crate returns it; it lets
    /// callers represent reports that hold retrieval scores only.
    NotScored,
    /// Evidence was measured. Always set by [`TestSet::evaluate_report`], even
    /// when no query has evidence.
    Scored,
}

impl fmt::Display for EvidenceReportStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EvidenceReportStatus::NotScored => write!(f, "not_scored"),
            EvidenceReportStatus::Scored => write!(f, "scored"),
        }
    }
}

impl fmt::Display for Evaluation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "P@{k}: {p_at_k:.4}\nR@{k}: {r_at_k:.4}\nF1@{k}: {f1:.4}\nMAP@{k}: {map:.4}\nMRR@{k}: {mrr:.4}\nNDCG@{k}: {ndcg:.4}",
            k = self.k,
            p_at_k = self.precision_at_k,
            r_at_k = self.recall_at_k,
            f1 = self.f1_at_k,
            map = self.mean_average_precision,
            mrr = self.mean_reciprocal_rank,
            ndcg = self.normalized_discounted_cumulative_gain,
        )
    }
}
