use std::{
    collections::{BTreeSet, HashMap},
    convert::Infallible,
};

use repo_reaper_postings_kernel::{intersect, union};
use repo_reaper_types::DocId;

use super::{RegexCandidateDiagnostics, RegexCandidatePlan, RegexCandidateSelection, Trigram};

const MAX_SELECTED_TRIGRAMS: usize = 8;

/// Looks up posting lists, which must be strictly increasing.
pub(crate) trait RegexPostingSource {
    type Error;

    fn posting_len(&self, trigram: &Trigram) -> Result<Option<usize>, Self::Error>;
    fn postings(&self, trigram: &Trigram) -> Result<Option<Vec<u32>>, Self::Error>;
}

impl RegexPostingSource for HashMap<Trigram, BTreeSet<DocId>> {
    type Error = Infallible;

    fn posting_len(&self, trigram: &Trigram) -> Result<Option<usize>, Self::Error> {
        Ok(self.get(trigram).map(BTreeSet::len))
    }

    fn postings(&self, trigram: &Trigram) -> Result<Option<Vec<u32>>, Self::Error> {
        Ok(self
            .get(trigram)
            .map(|doc_ids| doc_ids.iter().map(|doc_id| doc_id.as_u32()).collect()))
    }
}

pub(crate) fn plan_candidates(
    plan: &RegexCandidatePlan,
    postings: &HashMap<Trigram, BTreeSet<DocId>>,
    all_doc_ids: &[DocId],
) -> RegexCandidateSelection {
    try_plan_candidates(plan, postings, all_doc_ids).unwrap_or_else(|never| match never {})
}

pub(crate) fn try_plan_candidates<S>(
    plan: &RegexCandidatePlan,
    postings: &S,
    all_doc_ids: &[DocId],
) -> Result<RegexCandidateSelection, S::Error>
where
    S: RegexPostingSource,
{
    let mut selected_trigrams = Vec::new();
    let found = evaluate(plan, postings, all_doc_ids.len(), &mut selected_trigrams)?;
    let fell_back_to_full_scan = found.is_none();
    let candidates = match found {
        Some(doc_ids) => doc_ids.into_iter().map(DocId::from_u32).collect(),
        None => all_doc_ids.iter().copied().collect::<BTreeSet<_>>(),
    };

    Ok(RegexCandidateSelection {
        diagnostics: RegexCandidateDiagnostics {
            full_corpus_count: all_doc_ids.len(),
            candidate_count: candidates.len(),
            selected_trigram_count: selected_trigrams.len(),
            selected_trigrams,
            fell_back_to_full_scan,
        },
        candidates,
    })
}

/// Returns the documents satisfying the plan, or `None` when reading postings
/// would not beat scanning every document.
fn evaluate<S>(
    plan: &RegexCandidatePlan,
    postings: &S,
    corpus_len: usize,
    selected: &mut Vec<Trigram>,
) -> Result<Option<Vec<u32>>, S::Error>
where
    S: RegexPostingSource,
{
    match plan {
        RegexCandidatePlan::All => Ok(None),
        RegexCandidatePlan::And(trigrams) => {
            evaluate_trigrams(trigrams, postings, corpus_len, selected)
        }
        RegexCandidatePlan::Or(plans) => {
            let mut candidates = Vec::new();
            for plan in plans {
                let Some(found) = evaluate(plan, postings, corpus_len, selected)? else {
                    return Ok(None);
                };
                candidates = union(&candidates, &found);
            }
            Ok(Some(candidates))
        }
        RegexCandidatePlan::AllOf(plans) => {
            let mut candidates: Option<Vec<u32>> = None;
            for plan in plans {
                let Some(found) = evaluate(plan, postings, corpus_len, selected)? else {
                    continue;
                };
                let narrowed = match candidates {
                    Some(candidates) => intersect(&candidates, &found),
                    None => found,
                };
                if narrowed.is_empty() {
                    return Ok(Some(narrowed));
                }
                candidates = Some(narrowed);
            }
            Ok(candidates)
        }
    }
}

fn evaluate_trigrams<S>(
    trigrams: &[Trigram],
    postings: &S,
    corpus_len: usize,
    selected: &mut Vec<Trigram>,
) -> Result<Option<Vec<u32>>, S::Error>
where
    S: RegexPostingSource,
{
    let mut posting_sizes = Vec::with_capacity(trigrams.len());
    for trigram in trigrams {
        let Some(posting_len) = postings.posting_len(trigram)? else {
            selected.push(*trigram);
            return Ok(Some(Vec::new()));
        };
        posting_sizes.push((posting_len, *trigram));
    }
    posting_sizes.sort_unstable();

    let mut estimated_work = 0;
    let mut candidates: Option<Vec<u32>> = None;
    for (posting_len, trigram) in posting_sizes.into_iter().take(MAX_SELECTED_TRIGRAMS) {
        if estimated_work + posting_len >= corpus_len {
            break;
        }
        estimated_work += posting_len;
        selected.push(trigram);

        let found = postings.postings(&trigram)?.unwrap_or_default();
        candidates = Some(match candidates {
            Some(candidates) => intersect(&candidates, &found),
            None => found,
        });
    }
    Ok(candidates)
}
