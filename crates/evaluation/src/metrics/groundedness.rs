use std::{collections::HashSet, fmt, path::PathBuf};

use repo_reaper_ranking::Score;

use super::{GroundednessResult, util::ratio};
use crate::dataset::EvidenceSpan;

/// How much of the judged evidence the top `k` files bring back.
///
/// A span is cited when its file is retrieved; the ranking itself does not pick
/// spans. A cited span matches when its file is judged relevant. Spans are counted
/// once per distinct path, line range and snippet within a query.
///
/// ```
/// use repo_reaper_evaluation::dataset::EvidenceSpan;
/// use repo_reaper_evaluation::metrics::{GroundednessResult, evaluate_groundedness_at_k};
/// use repo_reaper_one_indexed::OneIndexed;
/// use repo_reaper_ranking::Score;
///
/// let judged = [("a.rs", true), ("noise.rs", false)].map(|(path, relevant)| GroundednessResult {
///     path: path.into(),
///     relevant,
///     evidence: vec![EvidenceSpan {
///         start_line: OneIndexed::MIN,
///         end_line: OneIndexed::MIN,
///         snippet: "x".into(),
///     }],
/// });
/// let ranked = ["a.rs", "noise.rs"].map(|path| Score { doc_path: path.into(), score: 0.0 });
/// let scores = evaluate_groundedness_at_k(&ranked, &judged, 2);
/// assert_eq!((scores.matching_evidence, scores.cited_evidence), (1, 2));
/// assert_eq!(scores.highlight_recall, 1.0);
/// assert_eq!(scores.highlight_precision, 0.5);
/// ```
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize, Default)]
pub struct GroundednessEvaluation {
    /// Rank cutoff. In an aggregate, the largest cutoff of its inputs.
    pub k: usize,
    /// Distinct spans of all relevant files, retrieved or not.
    pub expected_evidence: usize,
    /// Distinct spans of the retrieved files, relevant or not.
    pub cited_evidence: usize,
    /// Spans that are both expected and cited, so at most the smaller of the
    /// two.
    pub matching_evidence: usize,
    /// Retrieved results with at least one expected span. At most
    /// `total_citations`.
    pub grounded_citations: usize,
    /// Retrieved results with at least one judged span. Results without spans
    /// are left out, so this can be less than `k`.
    pub total_citations: usize,
    /// `matching_evidence / expected_evidence`, from 0 to 1. 0.0 when nothing is
    /// expected.
    pub highlight_recall: f64,
    /// `matching_evidence / cited_evidence`, from 0 to 1. 0.0 when nothing is
    /// cited.
    pub highlight_precision: f64,
    /// `grounded_citations / total_citations`, from 0 to 1. 0.0 when no result
    /// has a judged span. Counts files where `highlight_precision` counts spans.
    pub citation_precision: f64,
}

impl GroundednessEvaluation {
    /// Returns an evaluation at cutoff `k` with every count and ratio at zero.
    ///
    /// ```
    /// use repo_reaper_evaluation::metrics::GroundednessEvaluation;
    ///
    /// let empty = GroundednessEvaluation::zero(10);
    /// assert_eq!(empty.k, 10);
    /// assert_eq!(empty.expected_evidence, 0);
    /// assert_eq!(empty.highlight_recall, 0.0);
    /// ```
    pub fn zero(k: usize) -> Self {
        GroundednessEvaluation {
            k,
            ..GroundednessEvaluation::default()
        }
    }

    fn from_counts(
        k: usize,
        expected_evidence: usize,
        cited_evidence: usize,
        matching_evidence: usize,
        grounded_citations: usize,
        total_citations: usize,
    ) -> Self {
        GroundednessEvaluation {
            k,
            expected_evidence,
            cited_evidence,
            matching_evidence,
            grounded_citations,
            total_citations,
            highlight_recall: ratio(matching_evidence, expected_evidence),
            highlight_precision: ratio(matching_evidence, cited_evidence),
            citation_precision: ratio(grounded_citations, total_citations),
        }
    }
}

/// Scores the evidence of the first `k` ranked files for one query.
///
/// `results` holds the judgments of the query. Paths must be equal to match. If no
/// relevant file has evidence, or `k` is 0, everything is zero, including the
/// counts of cited spans.
///
/// ```
/// use repo_reaper_evaluation::dataset::EvidenceSpan;
/// use repo_reaper_evaluation::metrics::{GroundednessResult, evaluate_groundedness_at_k};
/// use repo_reaper_one_indexed::OneIndexed;
/// use repo_reaper_ranking::Score;
///
/// let judged = ["a.rs", "b.rs"].map(|path| GroundednessResult {
///     path: path.into(),
///     relevant: true,
///     evidence: vec![EvidenceSpan {
///         start_line: OneIndexed::MIN,
///         end_line: OneIndexed::MIN,
///         snippet: "x".into(),
///     }],
/// });
/// let ranked = [Score { doc_path: "a.rs".into(), score: 1.0 }];
/// let scores = evaluate_groundedness_at_k(&ranked, &judged, 10);
/// // The span in b.rs was expected but never retrieved.
/// assert_eq!(scores.highlight_recall, 0.5);
/// assert_eq!(scores.citation_precision, 1.0);
/// ```
pub fn evaluate_groundedness_at_k(
    ranked_docs: &[Score],
    results: &[GroundednessResult],
    k: usize,
) -> GroundednessEvaluation {
    if k == 0 {
        return GroundednessEvaluation::zero(k);
    }

    let expected_evidence = expected_evidence(results);
    if expected_evidence.is_empty() {
        return GroundednessEvaluation::zero(k);
    }

    let cutoff_docs = &ranked_docs[..ranked_docs.len().min(k)];
    let cited_evidence = cited_evidence(cutoff_docs, results);
    let matching_evidence = cited_evidence.intersection(&expected_evidence).count();

    let grounded_citations = cutoff_docs
        .iter()
        .filter(|doc| {
            results.iter().any(|result| {
                result.path == doc.doc_path
                    && result.evidence.iter().any(|span| {
                        expected_evidence.contains(&(result.path.clone(), span.clone()))
                    })
            })
        })
        .count();
    let total_citations = cutoff_docs
        .iter()
        .filter(|doc| {
            results
                .iter()
                .any(|result| result.path == doc.doc_path && !result.evidence.is_empty())
        })
        .count();

    GroundednessEvaluation::from_counts(
        k,
        expected_evidence.len(),
        cited_evidence.len(),
        matching_evidence,
        grounded_citations,
        total_citations,
    )
}

fn expected_evidence(results: &[GroundednessResult]) -> HashSet<(PathBuf, EvidenceSpan)> {
    results
        .iter()
        .filter(|result| result.relevant)
        .flat_map(|result| {
            result
                .evidence
                .iter()
                .cloned()
                .map(|span| (result.path.clone(), span))
        })
        .collect()
}

fn cited_evidence(
    ranked_docs: &[Score],
    results: &[GroundednessResult],
) -> HashSet<(PathBuf, EvidenceSpan)> {
    ranked_docs
        .iter()
        .flat_map(|doc| {
            results
                .iter()
                .filter(move |result| result.path == doc.doc_path)
                .flat_map(|result| {
                    result
                        .evidence
                        .iter()
                        .cloned()
                        .map(|span| (result.path.clone(), span))
                })
        })
        .collect()
}

/// Sums the counts of all queries and recomputes the ratios from the totals.
///
/// Queries with more evidence therefore weigh more, unlike in
/// [`average_evaluations`](super::average_evaluations). `k` is the largest of the
/// inputs. An empty slice gives all zeros.
///
/// ```
/// use repo_reaper_evaluation::metrics::{GroundednessEvaluation, aggregate_groundedness};
///
/// let query = |matching_evidence, expected_evidence| GroundednessEvaluation {
///     matching_evidence,
///     expected_evidence,
///     ..GroundednessEvaluation::zero(10)
/// };
/// let total = aggregate_groundedness(&[query(1, 1), query(0, 3)]);
/// assert_eq!(total.expected_evidence, 4);
/// assert_eq!(total.highlight_recall, 0.25);
/// ```
pub fn aggregate_groundedness(evaluations: &[GroundednessEvaluation]) -> GroundednessEvaluation {
    if evaluations.is_empty() {
        return GroundednessEvaluation::default();
    }

    let counts = evaluations
        .iter()
        .fold(GroundednessEvaluation::zero(0), |acc, evaluation| {
            GroundednessEvaluation {
                k: acc.k.max(evaluation.k),
                expected_evidence: acc.expected_evidence + evaluation.expected_evidence,
                cited_evidence: acc.cited_evidence + evaluation.cited_evidence,
                matching_evidence: acc.matching_evidence + evaluation.matching_evidence,
                grounded_citations: acc.grounded_citations + evaluation.grounded_citations,
                total_citations: acc.total_citations + evaluation.total_citations,
                highlight_recall: 0.0,
                highlight_precision: 0.0,
                citation_precision: 0.0,
            }
        });

    GroundednessEvaluation::from_counts(
        counts.k,
        counts.expected_evidence,
        counts.cited_evidence,
        counts.matching_evidence,
        counts.grounded_citations,
        counts.total_citations,
    )
}

impl fmt::Display for GroundednessEvaluation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "highlight recall@{k}: {highlight_recall:.4}\nhighlight precision@{k}: {highlight_precision:.4}\ncitation precision@{k}: {citation_precision:.4}",
            k = self.k,
            highlight_recall = self.highlight_recall,
            highlight_precision = self.highlight_precision,
            citation_precision = self.citation_precision,
        )
    }
}
