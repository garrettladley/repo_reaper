//! Position lists, their packed encodings and the queries over them.
//!
//! Positions are zero-based token offsets within a document or field. A [`PositionList`] owns
//! them, a [`PositionSlice`] borrows them, and a [`Cursor`] walks them for phrase and proximity
//! queries. The remaining functions pack positions and counts into machine words. They return
//! `None` when a value does not fit, so the caller can use a wider format.
//!
//! The non-test code is verified with Verus, except for serialization and a few iterator
//! helpers.
//!
//! ```
//! use repo_reaper_position_kernel::{Cursor, PositionList, phrase_and_span};
//!
//! // "error handling" in a file with "error" at 3 and 10, and "handling" at 11.
//! let error = PositionList::from_positions(&[3, 10]).unwrap();
//! let handling = PositionList::from_positions(&[11]).unwrap();
//!
//! let (matches, distance) = phrase_and_span(Cursor::new(&error), Cursor::new(&handling));
//! assert_eq!((matches, distance), (1, 1));
//! ```
#![cfg_attr(verus_only, feature(proc_macro_hygiene))]

#[cfg(verus_only)]
use vstd::prelude::*;

#[cfg(not(verus_only))]
macro_rules! proof {
    ($($step:tt)*) => {};
}

mod hits;
mod packed;
mod transpose;
mod vbyte;
mod window;
#[cfg(not(verus_only))]
mod wire;

pub use hits::{HitWidth, extend_hit, hit_width, pop_hit, prepend_extended, prepend_hit};
pub use packed::{
    REGION_GAP, decode_length, encode_length, extend_header, field_words, header_parts,
    inline_field, narrow_counts, next_region, pack_run, short_header, split_count, tag_count,
    valid_positions, valid_slice,
};
pub use transpose::{count_first, count_last, transpose_pair};
pub use vbyte::{Word, posting_range, read_vbyte, short_posting, vbyte_head};
pub use window::{Cursor, PositionSlice, minimum_span, phrase_and_span};

/// Non-decreasing `u32` token positions, stored as a first position and the gaps after it.
///
/// A list always holds at least one position. Duplicates are allowed and stored as zero gaps.
/// A singleton needs no heap allocation. The most recent position makes append constant-time.
///
/// Serializes as `first` and `gaps`. Deserializing fails if a position would exceed `u32::MAX`.
///
/// ```
/// use repo_reaper_position_kernel::PositionList;
///
/// let list = PositionList::from_positions(&[3, 7, 7, 12]).unwrap();
/// let json = serde_json::to_string(&list)?;
/// assert_eq!(json, r#"{"first":3,"gaps":[4,0,5]}"#);
///
/// let decoded: PositionList = serde_json::from_str(&json)?;
/// assert_eq!(decoded.positions(), [3, 7, 7, 12]);
/// # Ok::<(), serde_json::Error>(())
/// ```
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
    /// Creates a list holding one position, without allocating.
    ///
    /// ```
    /// use repo_reaper_position_kernel::PositionList;
    ///
    /// let list = PositionList::single(5);
    /// assert_eq!(list.positions(), [5]);
    /// assert!(list.gaps().is_empty());
    /// ```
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

    /// Appends a position and returns `true`, or returns `false` if it is below the last one.
    ///
    /// Rejects out-of-order positions without mutating the list. Repeating the last position is
    /// accepted.
    ///
    /// ```
    /// use repo_reaper_position_kernel::PositionList;
    ///
    /// let mut list = PositionList::single(4);
    /// assert!(list.push(9));
    /// assert!(!list.push(8));
    /// assert_eq!(list.positions(), [4, 9]);
    /// ```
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

    /// Encodes positions that are already in non-decreasing order.
    ///
    /// Returns `None` if the slice is empty or any position is below the one before it.
    ///
    /// ```
    /// use repo_reaper_position_kernel::PositionList;
    ///
    /// let list = PositionList::from_positions(&[2, 6, 7]).unwrap();
    /// assert_eq!((list.first(), list.gaps()), (2, &[4, 1][..]));
    ///
    /// assert_eq!(PositionList::from_positions(&[6, 2]), None);
    /// assert_eq!(PositionList::from_positions(&[]), None);
    /// ```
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

    /// Returns the difference between each position and the one before it.
    ///
    /// There is one gap fewer than there are positions, so a singleton has none.
    ///
    /// ```
    /// use repo_reaper_position_kernel::PositionList;
    ///
    /// let list = PositionList::from_positions(&[10, 11, 11, 20]).unwrap();
    /// assert_eq!(list.gaps(), [1, 0, 9]);
    /// ```
    #[cfg_attr(verus_only, verus_spec(result =>
        ensures result@ == self.deltas(),
    ))]
    pub fn gaps(&self) -> &[u32] {
        &self.gaps
    }

    /// Returns the smallest position, the base that the gaps add up from.
    ///
    /// ```
    /// use repo_reaper_position_kernel::PositionList;
    ///
    /// let list = PositionList::from_positions(&[10, 11, 20]).unwrap();
    /// assert_eq!(list.first(), 10);
    /// ```
    #[cfg_attr(verus_only, verus_spec(result =>
        ensures result == self.start(),
    ))]
    pub fn first(&self) -> u32 {
        self.first
    }

    /// Decodes every position into a new vector, in order and including duplicates.
    ///
    /// Use a [`Cursor`] to read positions without allocating.
    ///
    /// ```
    /// use repo_reaper_position_kernel::PositionList;
    ///
    /// let mut list = PositionList::single(1);
    /// list.push(1);
    /// list.push(8);
    /// assert_eq!(list.positions(), [1, 1, 8]);
    /// ```
    #[cfg_attr(verus_only, verus_spec(result =>
        requires exists|xs: Seq<u32>| #[trigger] self.represents(xs),
        ensures forall|xs: Seq<u32>| #[trigger] self.represents(xs) ==> result@ == xs,
    ))]
    pub fn positions(&self) -> Vec<u32> {
        self.as_slice().positions()
    }
}

#[cfg(test)]
mod tests {
    use quickcheck::quickcheck;

    use super::PositionList;

    quickcheck! {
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
