//! Score the union of two ordered posting lists without materializing scores
//! or resolving the positions again by document ID.

use std::collections::BinaryHeap;

use repo_reaper_documents::StaticQualitySignals;
use repo_reaper_position_kernel::{Cursor, phrase_and_span};
use repo_reaper_postings::{PostingList, TermDocument};
use repo_reaper_query::AnalyzedQuery;
use repo_reaper_reader::{RankedIndexReader, idf};
use repo_reaper_types::{DocId, DocumentField};

use super::ProximityConfig;
use crate::{BM25, selection::Candidate};

pub(crate) fn ranked_pair<'a>(
    index: &'a impl RankedIndexReader,
    query: &AnalyzedQuery,
    bm: &BM25,
    config: &ProximityConfig,
    k: usize,
) -> Option<Vec<Candidate<'a>>> {
    if k == 0
        || k > 32
        || query.len() != 2
        || config.window == 0
        || !config.phrase_boost.is_finite()
        || config.phrase_boost < 0.0
        || !config.proximity_boost.is_finite()
        || config.proximity_boost < 0.0
    {
        return None;
    }
    let mut terms = query.terms();
    let (first, x) = terms.next()?;
    let (second, y) = terms.next()?;
    let (a, x, b, y, phrase_boost) = match query.phrases() {
        [] => (first, x, second, y, 0.0),
        [phrase] => match phrase.terms.as_slice() {
            [a, b] if a == first && b == second => (a, x, b, y, config.phrase_boost),
            [a, b] if a == second && b == first => (a, y, b, x, config.phrase_boost),
            _ => return None,
        },
        _ => return None,
    };
    let left = index.postings(a)?;
    let right = index.postings(b)?;
    let avg = index.avg_doc_length();
    let score = |df, weight| {
        let idf = idf(index.num_docs(), df);
        move |doc: &TermDocument| {
            bm.score_term(
                weight,
                idf,
                doc.term_freq() as f64,
                doc.length() as f64,
                avg,
            )
        }
    };
    let left_score = score(left.len(), x.weight);
    let right_score = score(right.len(), y.weight);
    let mut heap = BinaryHeap::<Candidate<'_>>::with_capacity(k);
    let proximity_cap = config.distance_bonus(0);
    let mut offer = |id: DocId, a: Option<&TermDocument>, b: Option<&TermDocument>| {
        let base = a.map_or(0.0, left_score) + b.map_or(0.0, right_score);
        let worst = if heap.len() == k {
            heap.peek().expect("full heap").score
        } else {
            f64::NEG_INFINITY
        };
        let positions = a.zip(b).and_then(|(l, r)| {
            Some((
                l.field_positions(DocumentField::Content)?,
                r.field_positions(DocumentField::Content)?,
            ))
        });
        // Each left occurrence contributes at most once. Keep the exact
        // addition order and resolve the path even for a score tie.
        let upper = base
            + positions.map_or(0.0, |(l, _)| {
                (l.gap_count() + 1) as f64 * phrase_boost + proximity_cap
            });
        if upper + StaticQualitySignals::MAX_PRIOR < worst {
            return;
        }
        let Some(metadata) = index.document(id) else {
            return;
        };
        let prior = metadata.quality_signals.prior_score();
        if upper + prior < worst {
            return;
        }
        let bonus = positions.map_or(0.0, |(l, r)| {
            let (hits, span) = phrase_and_span(Cursor::from_slice(l), Cursor::from_slice(r));
            hits as f64 * phrase_boost + config.distance_bonus(span)
        });
        let candidate = Candidate {
            metadata,
            score: base + bonus + prior,
        };
        if heap.len() < k {
            heap.push(candidate);
        } else if let Some(mut top) = heap.peek_mut()
            && candidate < *top
        {
            *top = candidate;
        }
    };
    ordered_union(&left, &right, &mut offer)?;
    Some(heap.into_sorted_vec())
}

/// Foreign readers may iterate in arbitrary order. An inversion or duplicate
/// in either input makes the merged IDs non-increasing, so fall back to the
/// general scorer in that case.
fn ordered_union<P: PostingList>(
    left: &P,
    right: &P,
    mut visit: impl FnMut(DocId, Option<&TermDocument>, Option<&TermDocument>),
) -> Option<()> {
    let mut a = left.iter().peekable();
    let mut b = right.iter().peekable();
    let mut previous = None;
    loop {
        let id = match (a.peek(), b.peek()) {
            (Some(x), Some(y)) => x.0.min(y.0),
            (Some(x), None) | (None, Some(x)) => x.0,
            (None, None) => return Some(()),
        };
        if previous.is_some_and(|p| p >= id) {
            return None;
        }
        previous = Some(id);
        let x = a.next_if(|x| x.0 == id).map(|x| x.1);
        let y = b.next_if(|y| y.0 == id).map(|y| y.1);
        visit(id, x, y);
    }
}
