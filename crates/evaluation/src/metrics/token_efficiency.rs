use std::{collections::HashSet, fmt, path::PathBuf};

use repo_reaper_index::InvertedIndex;
use repo_reaper_ranking::Score;

use super::{
    GroundednessResult,
    util::{estimate_tokens_from_bytes, ratio},
};

/// How much of the returned text is judged evidence.
///
/// Results are charged as whole files. Tokens are estimated at four bytes each,
/// rounded up.
///
/// ```
/// use repo_reaper_evaluation::metrics::{TokenEfficiencyEvaluation, aggregate_token_efficiency};
///
/// let scores = aggregate_token_efficiency(&[TokenEfficiencyEvaluation {
///     returned_bytes: 100,
///     relevant_evidence_bytes: 10,
///     ..TokenEfficiencyEvaluation::zero(5)
/// }]);
/// assert_eq!(scores.estimated_returned_tokens, 25);
/// assert_eq!(scores.estimated_relevant_evidence_tokens, 3);
/// assert_eq!(scores.evidence_density, 0.1);
/// ```
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize, Default)]
pub struct TokenEfficiencyEvaluation {
    /// Rank cutoff. In an aggregate, the largest cutoff of its inputs.
    pub k: usize,
    /// Total size in bytes of the retrieved files, as recorded in the index.
    /// Files missing from the index add nothing.
    pub returned_bytes: usize,
    /// `returned_bytes / 4`, rounded up.
    pub estimated_returned_tokens: usize,
    /// Total snippet bytes of the retrieved relevant files. Overlapping or
    /// repeated spans are counted each time.
    pub relevant_evidence_bytes: usize,
    /// `relevant_evidence_bytes / 4`, rounded up.
    pub estimated_relevant_evidence_tokens: usize,
    /// `relevant_evidence_bytes / returned_bytes`, normally from 0 to 1 and 0.0
    /// when nothing is returned. Overlapping spans, or snippets longer than
    /// their files, can push it above 1.
    pub evidence_density: f64,
}

impl TokenEfficiencyEvaluation {
    /// Returns an evaluation at cutoff `k` with every count and ratio at zero.
    ///
    /// ```
    /// use repo_reaper_evaluation::metrics::TokenEfficiencyEvaluation;
    ///
    /// let empty = TokenEfficiencyEvaluation::zero(10);
    /// assert_eq!(empty.k, 10);
    /// assert_eq!(empty.returned_bytes, 0);
    /// assert_eq!(empty.evidence_density, 0.0);
    /// ```
    pub fn zero(k: usize) -> Self {
        TokenEfficiencyEvaluation {
            k,
            ..TokenEfficiencyEvaluation::default()
        }
    }

    fn from_counts(k: usize, returned_bytes: usize, relevant_evidence_bytes: usize) -> Self {
        TokenEfficiencyEvaluation {
            k,
            returned_bytes,
            estimated_returned_tokens: estimate_tokens_from_bytes(returned_bytes),
            relevant_evidence_bytes,
            estimated_relevant_evidence_tokens: estimate_tokens_from_bytes(relevant_evidence_bytes),
            evidence_density: ratio(relevant_evidence_bytes, returned_bytes),
        }
    }
}

/// Measures the size of the first `k` ranked files and of the evidence in them.
///
/// File sizes come from `inverted_index`. Unlike
/// [`evaluate_groundedness_at_k`](super::evaluate_groundedness_at_k), a query with
/// no evidence still counts the bytes it returned.
///
/// ```
/// use repo_reaper_evaluation::dataset::EvidenceSpan;
/// use repo_reaper_evaluation::metrics::{GroundednessResult, evaluate_token_efficiency_at_k};
/// use repo_reaper_one_indexed::OneIndexed;
/// use repo_reaper_ranking::Score;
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
/// let ranked = [Score { doc_path: "lexer.rs".into(), score: 1.0 }];
/// let judged = [GroundednessResult {
///     path: "lexer.rs".into(),
///     relevant: true,
///     evidence: vec![EvidenceSpan {
///         start_line: OneIndexed::MIN,
///         end_line: OneIndexed::MIN,
///         snippet: "tokens".into(),
///     }],
/// }];
/// let scores = evaluate_token_efficiency_at_k(&ranked, &judged, &index, 5);
/// assert_eq!(scores.returned_bytes, "parse tokens".len());
/// assert_eq!(scores.relevant_evidence_bytes, "tokens".len());
/// assert_eq!(scores.evidence_density, 0.5);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn evaluate_token_efficiency_at_k(
    ranked_docs: &[Score],
    results: &[GroundednessResult],
    inverted_index: &InvertedIndex,
    k: usize,
) -> TokenEfficiencyEvaluation {
    if k == 0 {
        return TokenEfficiencyEvaluation::zero(k);
    }

    let cutoff_docs = &ranked_docs[..ranked_docs.len().min(k)];
    let returned_docs = cutoff_docs
        .iter()
        .filter_map(|doc| inverted_index.doc_id(&doc.doc_path))
        .filter_map(|doc_id| inverted_index.document(doc_id))
        .map(|metadata| (&metadata.path, metadata.file_size_bytes as usize))
        .collect::<Vec<_>>();
    let returned_bytes = returned_docs.iter().map(|(_, bytes)| bytes).sum();
    let retrieved_paths: HashSet<&PathBuf> = returned_docs.iter().map(|(path, _)| *path).collect();
    let relevant_evidence_bytes = results
        .iter()
        .filter(|result| result.relevant && retrieved_paths.contains(&result.path))
        .flat_map(|result| &result.evidence)
        .map(|span| span.snippet.len())
        .sum();

    TokenEfficiencyEvaluation::from_counts(k, returned_bytes, relevant_evidence_bytes)
}

/// Sums the byte counts of all queries and recomputes the rest from the totals.
///
/// Queries that return more bytes therefore weigh more. Tokens are rounded once,
/// after summing, so they can be fewer than the sum of the inputs' tokens. `k` is
/// the largest of the inputs. An empty slice gives all zeros.
///
/// ```
/// use repo_reaper_evaluation::metrics::{TokenEfficiencyEvaluation, aggregate_token_efficiency};
///
/// let query = |returned_bytes, relevant_evidence_bytes| TokenEfficiencyEvaluation {
///     returned_bytes,
///     relevant_evidence_bytes,
///     ..TokenEfficiencyEvaluation::zero(10)
/// };
/// let total = aggregate_token_efficiency(&[query(100, 100), query(300, 0)]);
/// assert_eq!(total.returned_bytes, 400);
/// assert_eq!(total.evidence_density, 0.25);
/// ```
pub fn aggregate_token_efficiency(
    evaluations: &[TokenEfficiencyEvaluation],
) -> TokenEfficiencyEvaluation {
    if evaluations.is_empty() {
        return TokenEfficiencyEvaluation::default();
    }

    let (k, returned_bytes, relevant_evidence_bytes) =
        evaluations
            .iter()
            .fold((0, 0, 0), |(max_k, returned, evidence), evaluation| {
                (
                    max_k.max(evaluation.k),
                    returned + evaluation.returned_bytes,
                    evidence + evaluation.relevant_evidence_bytes,
                )
            });

    TokenEfficiencyEvaluation::from_counts(k, returned_bytes, relevant_evidence_bytes)
}

impl fmt::Display for TokenEfficiencyEvaluation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "returned bytes@{k}: {returned_bytes}\nestimated returned tokens@{k}: {returned_tokens}\nrelevant evidence bytes@{k}: {evidence_bytes}\nestimated relevant evidence tokens@{k}: {evidence_tokens}\nevidence density@{k}: {evidence_density:.4}",
            k = self.k,
            returned_bytes = self.returned_bytes,
            returned_tokens = self.estimated_returned_tokens,
            evidence_bytes = self.relevant_evidence_bytes,
            evidence_tokens = self.estimated_relevant_evidence_tokens,
            evidence_density = self.evidence_density,
        )
    }
}
