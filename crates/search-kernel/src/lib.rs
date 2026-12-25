//! Sorted rows, masks and bounded vocabularies shared by the index and rankers.
#![cfg_attr(verus_only, feature(proc_macro_hygiene))]

#[cfg(verus_only)]
use vstd::prelude::*;

#[cfg(not(verus_only))]
macro_rules! proof {
    ($($step:tt)*) => {};
}

mod batch;
pub mod bit_matrix;
mod context;
mod coverage;
mod mask;
mod neighbors;
mod ordered;
mod profile;
mod signature;
mod slots;
mod terms;
mod vocabulary;

pub use batch::batch_width;
pub use context::LineBudget;
pub use coverage::{best_prefix, coverage_event, display_start, new_coverage_start};
pub use mask::{align_starts, record_bit};
pub use neighbors::previous_at_least;
pub use ordered::{lower_bound, next_common, remove, upsert};
pub use profile::{CodeWeights, code_weights, in_lead};
pub use signature::{mark_key, may_have_key, record_windows, six_key, triple_key};
pub use slots::DocumentSlots;
pub use terms::{MAX_PASSAGE_TERMS, MAX_QUERY_TERMS, QueryTerms};
pub use vocabulary::TermMask;

#[cfg(test)]
mod tests {
    use quickcheck::quickcheck;

    use super::lower_bound;

    quickcheck! {
        fn edits_match_an_ordered_map(edits: Vec<(u32, Option<u16>)>) -> bool {
            let mut map = std::collections::BTreeMap::new();
            let mut rows = Vec::new();
            for (key, edit) in edits {
                if let Some(value) = edit {
                    let at = super::upsert(&mut rows, key, value);
                    if rows.get(at) != Some(&(key, value)) {
                        return false;
                    }
                    map.insert(key, value);
                } else if super::remove(&mut rows, key) != map.remove(&key).is_some() {
                    return false;
                }
                if !rows.iter().copied().eq(map.iter().map(|(&k, &v)| (k, v))) {
                    return false;
                }
            }
            true
        }

        fn lower_bound_matches_partition(values: Vec<u32>, key: u32) -> bool {
            let mut values = values;
            values.sort_unstable();
            let rows: Vec<_> = values.iter().map(|&k| (k, ())).collect();
            lower_bound(&rows, key) == values.partition_point(|&k| k < key)
        }
    }
}
