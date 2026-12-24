//! Small executable kernels shared by the index and ranker.
#![cfg_attr(verus_only, feature(proc_macro_hygiene))]

#[cfg(verus_only)]
use vstd::prelude::*;

#[cfg(not(verus_only))]
macro_rules! proof {
    ($($step:tt)*) => {};
}

mod batch;
pub use batch::batch_width;
pub mod bit_matrix;
mod context;
pub use context::LineBudget;
mod coverage;
pub use coverage::{best_prefix, coverage_event, display_start, new_coverage_start};
mod delimiters;
pub use delimiters::{keyword_end, next_delimiter};
mod hits;
pub use hits::{HitWidth, extend_hit, hit_width, pop_hit, prepend_extended, prepend_hit};
mod lines;
mod record;
pub use lines::{
    adjacent_lines, advance_line, checked_line_range, covered_bytes, line_body_end, line_in_block,
    line_prefix, newline_block,
};
mod literal;
pub use literal::literal_frontier;
pub use record::path_size;
mod marker;
pub use marker::{dotted_version, header_marker};
mod mask;
pub use mask::{align_starts, record_bit};
mod neighbors;
pub use neighbors::previous_at_least;
mod ordered;
mod packed;
mod profile;
pub use profile::{CodeWeights, code_weights, in_lead};
mod quote;
pub use packed::{
    REGION_GAP, decode_length, encode_length, extend_header, field_words, header_parts,
    inline_field, narrow_counts, next_region, pack_run, short_header, split_count, tag_count,
    valid_positions, valid_slice,
};
pub use quote::closing_quote;
mod segment;
mod signature;
mod slots;
mod terms;
pub use slots::DocumentSlots;
pub use terms::{MAX_PASSAGE_TERMS, MAX_QUERY_TERMS, QueryTerms};
mod transpose;
pub use signature::{mark_key, may_have_key, record_windows, six_key, triple_key};
pub use transpose::{count_first, count_last, transpose_pair};
mod vocabulary;
pub use vocabulary::TermMask;
mod vbyte;
pub use vbyte::{Word, posting_range, read_vbyte, short_posting, vbyte_head};
mod window;
mod word;
pub use ordered::{lower_bound, next_common, remove, upsert};
pub use segment::{component_end, join_shortens, may_split, unicode_flags};
pub use window::{Cursor, PositionSlice, minimum_span, phrase_and_span};
pub use word::{word_ends, word_lanes};

/// A singleton needs no heap allocation. The most recent position makes append constant-time.
#[cfg_attr(not(verus_only), derive(Debug, Clone, PartialEq, Eq, serde::Serialize))]
pub struct PositionList {
    first: u32,
    #[cfg_attr(not(verus_only), serde(skip))]
    last: u32,
    gaps: Vec<u32>,
}

#[cfg(verus_only)]
verus! {
    impl PositionList {
        pub closed spec fn start(&self) -> u32 { self.first }
        pub closed spec fn end(&self) -> u32 { self.last }
        pub closed spec fn deltas(&self) -> Seq<u32> { self.gaps@ }
        pub closed spec fn represents(&self, xs: Seq<u32>) -> bool {
            &&& xs.len() == self.gaps.len() + 1
            &&& xs[0] == self.first
            &&& xs.last() == self.last
            &&& forall|i: int| 0 <= i < self.gaps.len() ==>
                xs[i] + #[trigger] self.gaps[i] == xs[i + 1]
        }
    }
}

#[cfg_attr(verus_only, verus_verify)]
impl PositionList {
    #[inline]
    #[cfg_attr(verus_only, verus_spec(result =>
        ensures result.represents(seq![position]),
    ))]
    pub fn single(position: u32) -> Self {
        Self {
            first: position,
            last: position,
            gaps: Vec::new(),
        }
    }

    /// Reject out-of-order positions without mutating the list.
    #[inline]
    #[cfg_attr(verus_only, verus_spec(accepted =>
        requires old(self).deltas().len() < usize::MAX,
        ensures
            accepted == (position >= old(self).end()),
            !accepted ==> *final(self) == *old(self),
            final(self).deltas().len() <= old(self).deltas().len() + 1,
            accepted ==> forall|xs: Seq<u32>| #[trigger] old(self).represents(xs) ==>
                final(self).represents(xs.push(position)),
    ))]
    pub fn push(&mut self, position: u32) -> bool {
        if position < self.last {
            return false;
        }
        self.gaps.push(position - self.last);
        self.last = position;
        proof! {
            assert forall|xs: Seq<u32>| #[trigger] old(self).represents(xs) implies
                self.represents(xs.push(position)) by {
                assert forall|i: int| 0 <= i < self.gaps.len() implies
                    xs.push(position)[i] + #[trigger] self.gaps[i] == xs.push(position)[i + 1] by {
                    if i == old(self).gaps.len() {
                        assert(xs[i] == old(self).last);
                    } else {
                        assert(self.gaps[i] == old(self).gaps[i]);
                    }
                }
            }
        }
        true
    }

    #[cfg_attr(verus_only, verus_spec(result =>
        ensures
            result matches Some(list) ==> list.represents(positions@),
            positions.len() > 0 && (forall|i: int| 1 <= i < positions.len() ==>
                positions[i - 1] <= #[trigger] positions[i]) ==> result.is_some(),
    ))]
    pub fn from_positions(positions: &[u32]) -> Option<Self> {
        if positions.is_empty() {
            return None;
        }
        let mut list = Self::single(positions[0]);
        let mut i = 1;
        proof! { assert(positions@.take(1) =~= seq![positions[0]]); }
        #[cfg_attr(verus_only, verus_spec(
            invariant
                1 <= i <= positions.len(),
                list.represents(positions@.take(i as int)),
            decreases positions.len() - i,
        ))]
        while i < positions.len() {
            proof! {
                assert(list.last == positions[i as int - 1]);
                assert(positions@.take(i as int).push(positions[i as int]) =~= positions@.take(i + 1));
            }
            if !list.push(positions[i]) {
                return None;
            }
            i += 1;
        }
        proof! { assert(positions@.take(i as int) =~= positions@); }
        Some(list)
    }

    #[cfg_attr(verus_only, verus_spec(result =>
        ensures result@ == self.deltas(),
    ))]
    pub fn gaps(&self) -> &[u32] {
        &self.gaps
    }

    #[cfg_attr(verus_only, verus_spec(result =>
        ensures result == self.start(),
    ))]
    pub fn first(&self) -> u32 {
        self.first
    }

    #[cfg_attr(verus_only, verus_spec(result =>
        requires exists|xs: Seq<u32>| #[trigger] self.represents(xs),
        ensures forall|xs: Seq<u32>| #[trigger] self.represents(xs) ==> result@ == xs,
    ))]
    pub fn positions(&self) -> Vec<u32> {
        self.as_slice().positions()
    }
}

#[cfg(not(verus_only))]
mod wire;

#[cfg(test)]
mod tests {
    use quickcheck::quickcheck;

    use super::{PositionList, lower_bound};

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

        fn encoding_preserves_positions(values: Vec<u32>) -> bool {
            let mut values = values;
            values.sort_unstable();
            let Some(list) = PositionList::from_positions(&values) else {
                return values.is_empty();
            };
            let bytes = serde_json::to_vec(&list).unwrap();
            let decoded: PositionList = serde_json::from_slice(&bytes).unwrap();
            list == decoded && decoded.positions() == values
        }

        fn lower_bound_matches_partition(values: Vec<u32>, key: u32) -> bool {
            let mut values = values;
            values.sort_unstable();
            let rows: Vec<_> = values.iter().map(|&k| (k, ())).collect();
            lower_bound(&rows, key) == values.partition_point(|&k| k < key)
        }
    }

    #[test]
    fn rejects_decreasing_positions_and_corrupt_gaps() {
        assert!(PositionList::from_positions(&[3, 2]).is_none());
        let mut list = PositionList::single(1);
        assert!(list.push(u32::MAX));
        assert!(!list.push(0));
        assert_eq!(list.positions(), [1, u32::MAX]);
        assert!(
            serde_json::from_str::<PositionList>(r#"{"first":1,"gaps":[4294967295]}"#).is_err()
        );
    }
}
