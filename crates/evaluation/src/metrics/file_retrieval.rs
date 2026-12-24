use std::{collections::BTreeMap, path::PathBuf};

use repo_reaper_ranking::Score;

use super::{Evaluation, EvaluationSlice};
use crate::dataset::QueryShape;

pub fn evaluate_query_at_k(
    ranked_docs: &[Score],
    relevant_docs: &[PathBuf],
    k: usize,
) -> Evaluation {
    if k == 0 || relevant_docs.is_empty() {
        return Evaluation::zero(k);
    }

    // Removing a hit pays credit once, even with duplicate labels or ranked paths.
    let mut remaining: std::collections::HashSet<_> = relevant_docs.iter().collect();
    let relevant = remaining.len();
    let mut hits = 0;
    let mut reciprocal_rank = 0.0;
    let mut precision_sum = 0.0;
    let mut dcg = 0.0;
    for (i, doc) in ranked_docs.iter().take(k).enumerate() {
        if remaining.remove(&doc.doc_path) {
            hits += 1;
            let rank = (i + 1) as f64;
            if hits == 1 {
                reciprocal_rank = rank.recip();
            }
            precision_sum += hits as f64 / rank;
            dcg += discount(i);
            if remaining.is_empty() {
                break;
            }
        }
    }
    let ideal_dcg = (0..k.min(relevant)).map(discount).sum::<f64>();
    Evaluation {
        k,
        precision_at_k: hits as f64 / k as f64,
        recall_at_k: hits as f64 / relevant as f64,
        f1_at_k: 2.0 * hits as f64 / (k as f64 + relevant as f64),
        mean_average_precision: precision_sum / relevant as f64,
        mean_reciprocal_rank: reciprocal_rank,
        normalized_discounted_cumulative_gain: dcg / ideal_dcg,
    }
}

fn discount(zero_based_rank: usize) -> f64 {
    1.0 / ((zero_based_rank + 2) as f64).log2()
}

pub fn average_evaluations(evaluations: &[Evaluation]) -> Evaluation {
    if evaluations.is_empty() {
        return Evaluation::default();
    }

    let n = evaluations.len() as f64;
    let sum = evaluations
        .iter()
        .fold(Evaluation::default(), |acc, eval| Evaluation {
            k: acc.k.max(eval.k),
            precision_at_k: acc.precision_at_k + eval.precision_at_k,
            f1_at_k: acc.f1_at_k + eval.f1_at_k,
            recall_at_k: acc.recall_at_k + eval.recall_at_k,
            mean_average_precision: acc.mean_average_precision + eval.mean_average_precision,
            mean_reciprocal_rank: acc.mean_reciprocal_rank + eval.mean_reciprocal_rank,
            normalized_discounted_cumulative_gain: acc.normalized_discounted_cumulative_gain
                + eval.normalized_discounted_cumulative_gain,
        });

    Evaluation {
        k: sum.k,
        precision_at_k: sum.precision_at_k / n,
        f1_at_k: sum.f1_at_k / n,
        recall_at_k: sum.recall_at_k / n,
        mean_average_precision: sum.mean_average_precision / n,
        mean_reciprocal_rank: sum.mean_reciprocal_rank / n,
        normalized_discounted_cumulative_gain: sum.normalized_discounted_cumulative_gain / n,
    }
}

pub(crate) fn evaluation_slices(evaluations: &[(QueryShape, Evaluation)]) -> Vec<EvaluationSlice> {
    let mut by_shape: BTreeMap<QueryShape, Vec<Evaluation>> = BTreeMap::new();

    evaluations.iter().for_each(|(shape, evaluation)| {
        by_shape.entry(*shape).or_default().push(evaluation.clone());
    });

    by_shape
        .into_iter()
        .map(|(query_shape, evaluations)| EvaluationSlice {
            query_shape,
            metric_family: query_shape.metric_family(),
            query_count: evaluations.len(),
            metrics: average_evaluations(&evaluations),
        })
        .collect()
}
