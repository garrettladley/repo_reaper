//! Streaming positional queries over gap-encoded lists.

#[cfg(verus_only)]
use vstd::prelude::*;

use super::PositionList;

/// A borrowed position list, read in place from plain gaps or packed 16-bit pairs.
///
/// Borrow full-width deltas, or pairs of 16-bit values starting with
/// the initial position. The count occupies padding on 64-bit targets.
///
/// Two slices are equal if they have the same first position and gaps, whichever way each is
/// stored.
///
/// ```
/// use repo_reaper_position_kernel::PositionSlice;
///
/// let plain = PositionSlice::from_gaps(3, &[4, 2]);
/// let words = [3 + 4 * 65536, 2];
/// let packed = PositionSlice::from_pairs(&words, 3).unwrap();
/// assert_eq!(plain, packed);
/// assert_eq!(packed.positions(), [3, 7, 9]);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct PositionSlice<'a> {
    first: u32,
    words: &'a [u32],
    pairs: u32,
}

#[cfg(not(verus_only))]
impl PartialEq for PositionSlice<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.first == other.first && self.iter_gaps().eq(other.iter_gaps())
    }
}

#[cfg(not(verus_only))]
impl Eq for PositionSlice<'_> {}

/// A forward-only reader over a position list, always resting on one position.
///
/// Copying a cursor is cheap and saves its place.
///
/// ```
/// use repo_reaper_position_kernel::{Cursor, PositionList};
///
/// let list = PositionList::from_positions(&[2, 5, 9]).unwrap();
/// let mut cursor = Cursor::new(&list);
/// assert_eq!(cursor.position(), 2);
/// assert!(cursor.advance());
/// assert_eq!(cursor.position(), 5);
/// assert!(cursor.seek(9));
/// assert!(!cursor.advance());
/// ```
#[derive(Clone, Copy)]
pub struct Cursor<'a> {
    list: PositionSlice<'a>,
    offset: usize,
    current: u32,
}

#[cfg(verus_only)]
verus! {
    impl<'a> PositionSlice<'a> {
        pub closed spec fn start(&self) -> u32 { self.first }
        pub closed spec fn well_formed(&self) -> bool {
            self.pairs == 0 || (1 <= self.pairs <= 4095 &&
                self.words.len() == (self.pairs + 1) / 2)
        }
        pub closed spec fn deltas(&self) -> Seq<u32> {
            if self.pairs == 0 { self.words@ }
            else { Seq::new((self.pairs - 1) as nat, |i: int|
                if i % 2 == 0 { self.words@[i / 2] / 65536 }
                else { self.words@[i / 2 + 1] % 65536 }) }
        }
        pub closed spec fn represents(&self, xs: Seq<u32>) -> bool {
            &&& self.well_formed()
            &&& xs.len() == self.deltas().len() + 1
            &&& xs[0] == self.first
            &&& forall|i: int| 0 <= i < self.deltas().len() ==>
                xs[i] + #[trigger] self.deltas()[i] == xs[i+1]
        }
    }
    proof fn same_positions(view: PositionSlice, xs: Seq<u32>, ys: Seq<u32>, i:int)
        requires view.represents(xs), view.represents(ys), 0 <= i < xs.len(),
        ensures xs[i] == ys[i],
        decreases i,
    {
        if i > 0 {
            same_positions(view, xs, ys, i - 1);
            assert(xs[i-1] + view.deltas()[i-1] == xs[i]);
            assert(ys[i-1] + view.deltas()[i-1] == ys[i]);
        }
    }

    impl<'a> Cursor<'a> {
        pub closed spec fn follows(&self, before: Cursor) -> bool {
            self.list == before.list && self.offset == before.offset + 1
        }
        pub closed spec fn value(&self) -> u32 { self.current }
        pub closed spec fn left(&self) -> int {
            self.list.deltas().len() - self.offset
        }
        pub closed spec fn valid(&self) -> bool {
            &&& self.offset <= self.list.deltas().len()
            &&& exists|xs: Seq<u32>| #[trigger] self.list.represents(xs)
            &&& forall|xs: Seq<u32>| #[trigger] self.list.represents(xs) ==>
                    xs[self.offset as int] == self.current
        }
        /// A closed interval contains a position still available at this cursor.
        pub closed spec fn hits(&self, lo: u32, hi: u32) -> bool {
            exists|xs: Seq<u32>, i: int| #[trigger] self.list.represents(xs)
                && self.offset <= i < xs.len() && lo <= #[trigger] xs[i] <= hi
        }

        proof fn head_hits(&self, lo: u32, hi: u32)
            requires self.valid(), lo <= self.current <= hi,
            ensures self.hits(lo, hi),
        {
            let xs = choose|xs: Seq<u32>| self.list.represents(xs);
            assert(lo <= xs[self.offset as int] <= hi);
        }

        proof fn monotone(&self, xs: Seq<u32>, i: int)
            requires self.valid(), self.list.represents(xs), self.offset <= i < xs.len(),
            ensures self.current <= xs[i],
            decreases i - self.offset,
        {
            if self.offset < i {
                self.monotone(xs, i - 1);
                assert(xs[i - 1] + self.list.deltas()[i - 1] == xs[i]);
            }
        }

        proof fn head_below(&self, lo: u32, hi: u32)
            requires self.valid(), self.hits(lo,hi),
            ensures self.current <= hi,
        {
            let (xs,i) = choose|xs: Seq<u32>, i: int| #[trigger] self.list.represents(xs)
                && self.offset <= i < xs.len() && lo <= #[trigger] xs[i] <= hi;
            self.monotone(xs, i);
        }
    }
}

#[cfg_attr(verus_only, verus_verify)]
impl<'a> PositionSlice<'a> {
    /// Borrows a first position and the gaps after it, without checking them.
    ///
    /// Borrow encoded positions without expanding or rescanning them. For
    /// malformed external data an overflowing delta ends the readable prefix.
    ///
    /// ```
    /// use repo_reaper_position_kernel::PositionSlice;
    ///
    /// assert_eq!(PositionSlice::from_gaps(1, &[3, 5]).positions(), [1, 4, 9]);
    ///
    /// let overflowing = PositionSlice::from_gaps(1, &[3, u32::MAX, 5]);
    /// assert_eq!(overflowing.positions(), [1, 4]);
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(view =>
        ensures view.well_formed(), view.start() == first, view.deltas() == gaps@,
            forall|xs: Seq<u32>| #[trigger] view.represents(xs) <==>
                xs.len() == gaps.len() + 1 && xs[0] == first &&
                forall|i:int| 0 <= i < gaps.len() ==> xs[i] + #[trigger] gaps[i] == xs[i+1],
    ))]
    pub fn from_gaps(first: u32, gaps: &'a [u32]) -> Self {
        Self {
            first,
            words: gaps,
            pairs: 0,
        }
    }

    /// Returns the smallest position, without reading any gaps.
    ///
    /// ```
    /// use repo_reaper_position_kernel::PositionSlice;
    ///
    /// let words = [3 + 4 * 65536];
    /// assert_eq!(PositionSlice::from_pairs(&words, 2).unwrap().first(), 3);
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(first => ensures first == self.start(),))]
    pub fn first(self) -> u32 {
        self.first
    }

    /// Borrows `count` 16-bit values packed two to a word: the first position, then the gaps.
    ///
    /// Values occupy the low half first. An odd run has zero padding.
    /// [`pack_run`](crate::pack_run) writes this format.
    ///
    /// Returns `None` if `count` is not in `1..=4095`, `words` is not exactly `count / 2` rounded up
    /// words long, or the padding is not zero.
    ///
    /// ```
    /// use repo_reaper_position_kernel::PositionSlice;
    ///
    /// let words = [3 + 4 * 65536, 2];
    /// let view = PositionSlice::from_pairs(&words, 3).unwrap();
    /// assert_eq!(view.positions(), [3, 7, 9]);
    ///
    /// // Too many words for a count of 2.
    /// assert_eq!(PositionSlice::from_pairs(&words, 2), None);
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(out =>
        ensures
            out.is_some() <==> (1 <= count <= 4095 && words.len() == (count + 1)/2 &&
                (count % 2 == 0 || words@[words.len()-1] < 65536)),
            out matches Some(v) ==> (
                v.well_formed() && v.start() == words@[0] % 65536 &&
                v.deltas().len() + 1 == count &&
                forall|i:int| 0 <= i < count-1 ==> #[trigger] v.deltas()[i] ==
                    (if i % 2 == 0 { words@[i/2] / 65536 } else { words@[i/2+1] % 65536 })
            ),
    ))]
    pub fn from_pairs(words: &'a [u32], count: usize) -> Option<Self> {
        if count == 0 || count > 4095 || words.len() != count / 2 + count % 2 {
            return None;
        }
        if !count.is_multiple_of(2) && words[words.len() - 1] >= 65536 {
            return None;
        }
        let view = Self {
            first: words[0] % 65536,
            words,
            pairs: count as u32,
        };
        proof! {
            assert forall|i:int| 0 <= i < count-1 implies #[trigger] view.deltas()[i] ==
                (if i % 2 == 0 { words@[i/2] / 65536 } else { words@[i/2+1] % 65536 }) by {}
        }
        Some(view)
    }

    /// Returns the number of stored gaps, one fewer than the number of positions.
    ///
    /// Gaps after an overflow are counted even though no position can be read from them.
    ///
    /// ```
    /// use repo_reaper_position_kernel::PositionSlice;
    ///
    /// assert_eq!(PositionSlice::from_gaps(3, &[4, 2]).gap_count(), 2);
    /// assert_eq!(PositionSlice::from_gaps(3, &[]).gap_count(), 0);
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(n => ensures n == self.deltas().len(),))]
    pub fn gap_count(self) -> usize {
        if self.pairs == 0 {
            self.words.len()
        } else {
            self.pairs as usize - 1
        }
    }

    #[inline]
    #[cfg_attr(verus_only, verus_spec(g =>
        requires self.well_formed(), i < self.deltas().len(),
        ensures g == self.deltas()[i as int],
    ))]
    pub(crate) fn gap(&self, i: usize) -> u32 {
        if self.pairs == 0 {
            self.words[i]
        } else if i.is_multiple_of(2) {
            self.words[i / 2] / 65536
        } else {
            self.words[i / 2 + 1] % 65536
        }
    }

    /// Iterates over the gaps in order.
    ///
    /// Read each delta directly from a borrowed run without expanding it.
    ///
    /// ```
    /// use repo_reaper_position_kernel::PositionSlice;
    ///
    /// let words = [3 + 4 * 65536, 2];
    /// let mut gaps = PositionSlice::from_pairs(&words, 3).unwrap().iter_gaps();
    /// assert_eq!(gaps.len(), 2);
    /// assert_eq!(gaps.next(), Some(4));
    /// assert_eq!(gaps.next(), Some(2));
    /// ```
    #[cfg(not(verus_only))]
    pub fn iter_gaps(self) -> impl ExactSizeIterator<Item = u32> + 'a {
        (0..self.gap_count()).map(move |i| self.gap(i))
    }

    /// Returns the gaps as a slice, borrowed if stored plainly and allocated if packed.
    ///
    /// Expanded deltas for callers that need a slice. Cursors and scoring
    /// access packed values directly and do not allocate.
    ///
    /// ```
    /// use std::borrow::Cow;
    ///
    /// use repo_reaper_position_kernel::PositionSlice;
    ///
    /// let plain = PositionSlice::from_gaps(3, &[4, 2]).gaps();
    /// assert!(matches!(plain, Cow::Borrowed([4, 2])));
    ///
    /// let words = [3 + 4 * 65536, 2];
    /// let packed = PositionSlice::from_pairs(&words, 3).unwrap().gaps();
    /// assert_eq!(packed, plain);
    /// assert!(matches!(packed, Cow::Owned(_)));
    /// ```
    #[cfg(not(verus_only))]
    pub fn gaps(self) -> std::borrow::Cow<'a, [u32]> {
        if self.pairs == 0 {
            self.words.into()
        } else {
            self.iter_gaps().collect::<Vec<_>>().into()
        }
    }

    /// Decodes the positions into a new vector, stopping before any that would exceed `u32::MAX`.
    ///
    /// ```
    /// use repo_reaper_position_kernel::PositionSlice;
    ///
    /// let view = PositionSlice::from_gaps(10, &[0, 5]);
    /// assert_eq!(view.positions(), [10, 10, 15]);
    /// ```
    #[cfg_attr(verus_only, verus_spec(result =>
        requires exists|xs: Seq<u32>| #[trigger] self.represents(xs),
        ensures forall|xs: Seq<u32>| #[trigger] self.represents(xs) ==> result@ == xs,
    ))]
    pub fn positions(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.gap_count().saturating_add(1));
        let mut current = self.first;
        out.push(current);
        let mut i = 0;
        #[cfg_attr(verus_only, verus_spec(
            invariant
                i <= self.deltas().len(),
                exists|xs: Seq<u32>| #[trigger] self.represents(xs),
                forall|xs: Seq<u32>| #[trigger] self.represents(xs) ==>
                    out@ == xs.take(i + 1) && current == xs[i as int],
            decreases self.deltas().len() - i,
        ))]
        while i < self.gap_count() {
            proof! {
                let xs = choose|xs: Seq<u32>| self.represents(xs);
                assert(current + self.deltas()[i as int] == xs[i + 1]);
                assert forall|ys: Seq<u32>| #[trigger] self.represents(ys) implies
                    out@.push(ys[i + 1]) == ys.take(i + 2) by {
                    assert(out@.push(ys[i + 1]) =~= ys.take(i + 2));
                }
            }
            let gap = self.gap(i);
            if gap > u32::MAX - current {
                return out;
            }
            current += gap;
            out.push(current);
            i += 1;
        }
        proof! {
            assert forall|xs: Seq<u32>| #[trigger] self.represents(xs) implies out@ == xs by {
                assert(xs.take(i + 1) =~= xs);
            }
        }
        out
    }
}

#[cfg_attr(verus_only, verus_verify)]
impl PositionList {
    /// Borrows the whole list as a [`PositionSlice`], without copying.
    ///
    /// ```
    /// use repo_reaper_position_kernel::{PositionList, PositionSlice};
    ///
    /// let list = PositionList::from_positions(&[3, 7, 9]).unwrap();
    /// assert_eq!(list.as_slice(), PositionSlice::from_gaps(3, &[4, 2]));
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(view =>
        requires exists|xs: Seq<u32>| #[trigger] self.represents(xs),
        ensures view.start() == self.start(), view.deltas() == self.deltas(),
            forall|xs: Seq<u32>| #[trigger] view.represents(xs) ==> self.represents(xs),
            forall|xs: Seq<u32>| #[trigger] self.represents(xs) ==> view.represents(xs),
    ))]
    pub fn as_slice(&self) -> PositionSlice<'_> {
        let view = PositionSlice::from_gaps(self.first(), self.gaps());
        proof! {
            let xs = choose|xs: Seq<u32>| self.represents(xs);
            assert(view.represents(xs));
            assert forall|ys: Seq<u32>| #[trigger] view.represents(ys) implies self.represents(ys) by {
                same_positions(view, xs, ys, (xs.len() - 1) as int);
            }
            assert forall|ys: Seq<u32>| #[trigger] self.represents(ys) implies view.represents(ys) by {}
        }
        view
    }
}

#[cfg_attr(verus_only, verus_verify)]
impl<'a> Cursor<'a> {
    /// Creates a cursor resting on the first position of an owned list.
    ///
    /// ```
    /// use repo_reaper_position_kernel::{Cursor, PositionList};
    ///
    /// let list = PositionList::from_positions(&[6, 8]).unwrap();
    /// assert_eq!(Cursor::new(&list).position(), 6);
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(out =>
        requires exists|xs: Seq<u32>| #[trigger] list.represents(xs),
        ensures out.valid(), out.value() == list.start(),
            forall|lo: u32, hi: u32| #[trigger] out.hits(lo,hi) <==>
                exists|xs: Seq<u32>, i: int| #[trigger] list.represents(xs)
                    && 0 <= i < xs.len() && lo <= #[trigger] xs[i] <= hi,
    ))]
    pub fn new(list: &'a PositionList) -> Self {
        let view = list.as_slice();
        Self::from_slice(view)
    }

    /// Creates a cursor resting on the first position of a borrowed list.
    ///
    /// ```
    /// use repo_reaper_position_kernel::{Cursor, PositionSlice};
    ///
    /// let words = [3 + 4 * 65536, 2];
    /// let packed = PositionSlice::from_pairs(&words, 3).unwrap();
    /// let mut cursor = Cursor::from_slice(packed);
    /// assert_eq!(cursor.position(), 3);
    /// assert!(cursor.seek(9));
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(out =>
        requires exists|xs: Seq<u32>| #[trigger] list.represents(xs),
        ensures
            out.valid(),
            out.value() == list.start(),
            forall|lo: u32, hi: u32| #[trigger] out.hits(lo,hi) <==>
                exists|xs: Seq<u32>, i: int| #[trigger] list.represents(xs)
                    && 0 <= i < xs.len() && lo <= #[trigger] xs[i] <= hi,
    ))]
    pub fn from_slice(list: PositionSlice<'a>) -> Self {
        let cursor = Self {
            list,
            offset: 0,
            current: list.first,
        };
        proof! {
            assert forall|xs: Seq<u32>| #[trigger] list.represents(xs) implies
                xs[0] == cursor.current by {}
            let xs = choose|xs: Seq<u32>| list.represents(xs);
            assert(cursor.list.represents(xs));
            assert(cursor.offset <= cursor.list.deltas().len());
            assert forall|ys: Seq<u32>| #[trigger] cursor.list.represents(ys) implies ys[cursor.offset as int] == cursor.current by {}
            assert(cursor.valid());
            assert forall|lo: u32, hi: u32| #[trigger] cursor.hits(lo,hi) <==>
                (exists|xs: Seq<u32>, i: int| #[trigger] list.represents(xs)
                    && 0 <= i < xs.len() && lo <= #[trigger] xs[i] <= hi) by {
                assert(cursor.offset == 0);
            }
        }
        cursor
    }

    /// Returns the position the cursor rests on, which stays the last one once the list runs out.
    ///
    /// ```
    /// use repo_reaper_position_kernel::{Cursor, PositionSlice};
    ///
    /// let mut cursor = Cursor::from_slice(PositionSlice::from_gaps(4, &[3]));
    /// assert_eq!(cursor.position(), 4);
    /// cursor.advance();
    /// cursor.advance();
    /// assert_eq!(cursor.position(), 7);
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(out =>
        ensures out == self.value(),
    ))]
    pub fn position(&self) -> u32 {
        self.current
    }

    /// Moves to the next position, or returns `false` and stays put if there is none.
    ///
    /// Duplicates are separate steps. A gap that would pass `u32::MAX` counts as the end.
    ///
    /// ```
    /// use repo_reaper_position_kernel::{Cursor, PositionSlice};
    ///
    /// let mut cursor = Cursor::from_slice(PositionSlice::from_gaps(4, &[0, 3]));
    /// assert!(cursor.advance());
    /// assert_eq!(cursor.position(), 4);
    /// assert!(cursor.advance());
    /// assert_eq!(cursor.position(), 7);
    /// assert!(!cursor.advance());
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(advanced =>
        requires old(self).valid(),
        ensures
            final(self).valid(),
            advanced ==> final(self).left() == old(self).left() - 1,
            advanced ==> final(self).follows(*old(self)),
            !advanced ==> old(self).left() == 0,
            !advanced ==> *old(self) == *final(self),
            forall|lo: u32, hi: u32| #[trigger] old(self).hits(lo, hi) <==>
                (lo <= old(self).value() <= hi || (advanced && final(self).hits(lo,hi))),
    ))]
    pub fn advance(&mut self) -> bool {
        if self.offset == self.list.gap_count() {
            return false;
        }
        proof! {
            let xs = choose|xs: Seq<u32>| self.list.represents(xs);
            assert(self.current + self.list.deltas()[self.offset as int] == xs[self.offset + 1]);
            assert forall|xs: Seq<u32>| #[trigger] self.list.represents(xs) implies
                self.current + self.list.deltas()[self.offset as int] == xs[self.offset + 1] by {}
        }
        let gap = self.list.gap(self.offset);
        if gap > u32::MAX - self.current {
            return false;
        }
        self.current += gap;
        self.offset += 1;
        proof! {
            assert forall|lo: u32, hi: u32| #[trigger] old(self).hits(lo, hi) <==>
                (lo <= old(self).current <= hi || self.hits(lo,hi)) by {
                if old(self).hits(lo,hi) {
                    let (xs,i) = choose|xs: Seq<u32>, i: int| #[trigger] self.list.represents(xs)
                        && old(self).offset <= i < xs.len() && lo <= #[trigger] xs[i] <= hi;
                    if i == old(self).offset {
                        assert(xs[i] == old(self).current);
                    }
                }
                if lo <= old(self).current <= hi {
                    old(self).head_hits(lo,hi);
                }
                if self.hits(lo,hi) {
                    let (xs,i) = choose|xs: Seq<u32>, i: int| #[trigger] self.list.represents(xs)
                        && self.offset <= i < xs.len() && lo <= #[trigger] xs[i] <= hi;
                }
            }
        }
        true
    }

    /// Moves to the first remaining position at or after `target`, returning whether it equals `target`.
    ///
    /// Discard positions below the target, retaining every possible future hit. The cursor never
    /// moves back, and rests on the last position if all are below `target`. Takes linear time in
    /// the positions skipped.
    ///
    /// ```
    /// use repo_reaper_position_kernel::{Cursor, PositionSlice};
    ///
    /// let mut cursor = Cursor::from_slice(PositionSlice::from_gaps(2, &[4, 5]));
    /// assert!(cursor.seek(6));
    /// assert!(!cursor.seek(8));
    /// assert_eq!(cursor.position(), 11);
    /// assert!(!cursor.seek(6));
    /// assert_eq!(cursor.position(), 11);
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(found =>
        requires old(self).valid(),
        ensures
            final(self).valid(),
            found == old(self).hits(target,target),
            found == (final(self).value() == target),
            forall|lo: u32, hi: u32| target <= lo ==>
                (#[trigger] old(self).hits(lo,hi) <==> final(self).hits(lo,hi)),
    ))]
    pub fn seek(&mut self, target: u32) -> bool {
        #[cfg_attr(verus_only, verus_spec(
            invariant
                self.valid(),
                forall|lo: u32, hi: u32| target <= lo ==>
                    (#[trigger] old(self).hits(lo,hi) <==> self.hits(lo,hi)),
            decreases self.left(),
        ))]
        while self.current < target {
            if !self.advance() {
                proof! { assert(!self.hits(target,target)); }
                return false;
            }
        }
        proof! {
            if self.current == target {
                self.head_hits(target,target);
            } else if self.hits(target,target) {
                self.head_below(target,target);
            }
        }
        self.current == target
    }
}

#[cfg(verus_only)]
verus! {
    pub open spec fn ready(rows: Seq<Cursor>) -> bool {
        forall|i: int| 0 <= i < rows.len() ==> #[trigger] rows[i].valid()
    }

    pub open spec fn covers(rows: Seq<Cursor>, lo: u32, hi: u32) -> bool {
        lo <= hi && forall|i: int| 0 <= i < rows.len() ==> #[trigger] rows[i].hits(lo,hi)
    }

    pub open spec fn feasible(rows: Seq<Cursor>, span: u32) -> bool {
        exists|lo: u32, hi: u32| #[trigger] covers(rows,lo,hi) && hi - lo == span
    }

    pub open spec fn optimal(rows: Seq<Cursor>, span: u32) -> bool {
        feasible(rows,span) && forall|lo: u32, hi: u32| #[trigger] covers(rows,lo,hi) ==> hi - lo >= span
    }

    spec fn remaining(rows: Seq<Cursor>) -> nat
        decreases rows.len(),
    {
        if rows.len() == 0 { 0 } else {
            (rows[0].left() as nat) + remaining(rows.skip(1))
        }
    }

    proof fn reduce(rows: Seq<Cursor>, i: int, next: Cursor)
        requires 0 <= i < rows.len(), next.valid(), next.left() == rows[i].left() - 1,
        ensures remaining(rows.update(i,next)) < remaining(rows),
        decreases rows.len(),
    {
        if i == 0 {
            assert(rows.update(i,next).skip(1) =~= rows.skip(1));
        } else {
            assert(rows.update(i,next).skip(1) =~= rows.skip(1).update(i-1,next));
            reduce(rows.skip(1), i - 1, next);
        }
    }

    /// Every surviving window can be extended to an original one, and no
    /// original window narrower than the best seen so far has been discarded.
    spec fn preserves(original: Seq<Cursor>, rows: Seq<Cursor>, best: u32) -> bool {
        &&& forall|lo: u32, hi: u32| #[trigger] covers(rows,lo,hi) ==> covers(original,lo,hi)
        &&& forall|lo: u32, hi: u32| #[trigger] covers(original,lo,hi) && hi - lo < best ==>
                covers(rows,lo,hi)
    }

    spec fn minima(rows: Seq<Cursor>, first: int, last: int) -> bool {
        &&& 0 <= first < rows.len()
        &&& 0 <= last < rows.len()
        &&& forall|j: int| 0 <= j < rows.len() ==>
            rows[first].current <= #[trigger] rows[j].current <= rows[last].current
    }

    proof fn viable(rows: Seq<Cursor>, first: int, last: int)
        requires ready(rows), minima(rows,first,last),
        ensures covers(rows, rows[first].current, rows[last].current),
    {
        assert forall|j: int| 0 <= j < rows.len() implies
            #[trigger] rows[j].hits(rows[first].current, rows[last].current) by {
            rows[j].head_hits(rows[first].current,rows[last].current);
        }
    }

    proof fn eliminate(original: Seq<Cursor>, rows: Seq<Cursor>, best: u32,
        first: int, last: int, next: Cursor, advanced: bool)
        requires
            ready(rows), preserves(original,rows,best),
            minima(rows,first,last),
            best <= rows[last].current - rows[first].current,
            forall|lo: u32, hi: u32| #[trigger] rows[first].hits(lo,hi) <==>
                (lo <= rows[first].current <= hi || (advanced && next.hits(lo,hi))),
        ensures
            advanced ==> preserves(original,rows.update(first,next),best),
            !advanced ==> forall|lo: u32, hi: u32| #[trigger] covers(original,lo,hi) ==> hi-lo >= best,
    {
        let updated = rows.update(first,next);
        assert forall|lo: u32, hi: u32| #[trigger] covers(original,lo,hi) && hi-lo < best
            implies advanced && covers(updated,lo,hi) by {
            assert(covers(rows,lo,hi));
            rows[last].head_below(lo,hi);
            assert(lo > rows[first].current);
            assert(rows[first].hits(lo,hi));
            assert(advanced && next.hits(lo,hi));
            assert forall|j: int| 0 <= j < updated.len() implies #[trigger] updated[j].hits(lo,hi) by {
                if j != first { assert(rows[j].hits(lo,hi)); }
            }
        }
        if advanced {
            assert forall|lo: u32, hi: u32| #[trigger] covers(updated,lo,hi) implies covers(original,lo,hi) by {
                assert forall|j: int| 0 <= j < rows.len() implies #[trigger] rows[j].hits(lo,hi) by {
                    assert(updated[j].hits(lo,hi));
                }
                assert(covers(rows,lo,hi));
            }
        }
    }
}

#[inline]
#[cfg_attr(verus_only, verus_spec(pair =>
    requires rows.len() > 0,
    ensures minima(rows@,pair.0 as int,pair.1 as int),
))]
fn extremes(rows: &[Cursor<'_>]) -> (usize, usize) {
    let mut first = 0;
    let mut last = 0;
    let mut i = 1;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            1 <= i <= rows.len(), first < i, last < i,
            forall|j: int| 0 <= j < i ==>
                rows[first as int].current <= #[trigger] rows[j].current <= rows[last as int].current,
        decreases rows.len() - i,
    ))]
    while i < rows.len() {
        if rows[i].current < rows[first].current {
            first = i;
        }
        if rows[i].current > rows[last].current {
            last = i;
        }
        i += 1;
    }
    (first, last)
}

/// Width of the narrowest interval containing a position from every list.
///
/// The width is the largest position minus the smallest: 0 for a shared position, 1 for adjacent
/// ones. Returns `None` only if `rows` is empty. Positions a cursor has already passed are ignored.
///
/// The cursor slice is scratch space and is advanced in place. Each step scans all the cursors,
/// so the cost is at most the number of lists times the total number of positions.
///
/// ```
/// use repo_reaper_position_kernel::{Cursor, PositionSlice, minimum_span};
///
/// // Positions [1, 20], [5, 22] and [9, 23]: the narrowest window is 20..=23.
/// let mut rows = [
///     Cursor::from_slice(PositionSlice::from_gaps(1, &[19])),
///     Cursor::from_slice(PositionSlice::from_gaps(5, &[17])),
///     Cursor::from_slice(PositionSlice::from_gaps(9, &[14])),
/// ];
/// assert_eq!(minimum_span(&mut rows), Some(3));
/// assert_eq!(minimum_span(&mut []), None);
/// ```
#[cfg_attr(verus_only, verus_spec(span =>
    requires ready(old(rows)@),
    ensures
        old(rows).len() == 0 ==> span.is_none(),
        old(rows).len() > 0 ==> (span matches Some(width) && optimal(old(rows)@, width)),
))]
pub fn minimum_span(rows: &mut [Cursor<'_>]) -> Option<u32> {
    if rows.is_empty() {
        return None;
    }
    let mut best = u32::MAX;
    proof! {
        assert forall|j: int| 0 <= j < rows.len() implies #[trigger] rows@[j].hits(0,u32::MAX) by {
            rows@[j].head_hits(0,u32::MAX);
        }
        assert(covers(rows@,0,u32::MAX));
    }
    #[cfg_attr(verus_only, verus_spec(
        invariant
            rows.len() == old(rows).len(), rows.len() > 0, ready(rows@),
            feasible(old(rows)@,best),
            preserves(old(rows)@,rows@,best),
        decreases remaining(rows@),
    ))]
    loop {
        let (first, last) = extremes(rows);
        let width = rows[last].current - rows[first].current;
        if width < best {
            proof! {
                viable(rows@,first as int,last as int);
                assert(covers(old(rows)@,rows@[first as int].current,rows@[last as int].current));
            }
            best = width;
        }
        if best == 0 {
            return Some(0);
        }
        let mut next = rows[first];
        let advanced = next.advance();
        proof! {
            eliminate(old(rows)@,rows@,best,first as int,last as int,next,advanced);
        }
        if !advanced {
            return Some(best);
        }
        proof! { reduce(rows@, first as int, next); }
        rows[first] = next;
    }
}

#[cfg(verus_only)]
verus! {
    /// One match per left position including duplicates. The right occurrence
    /// can serve multiple left positions, just as in an exact phrase search.
    spec fn adjacent(xs: Seq<u32>, i: int, b: Cursor) -> nat
        decreases xs.len() - i when 0 <= i
    {
        if i >= xs.len() { 0 } else {
            let target = (xs[i] + 1) as u32;
            (if xs[i] < u32::MAX && b.hits(target,target) { 1nat } else { 0nat })
                + adjacent(xs, i + 1, b)
        }
    }

    impl<'a> Cursor<'a> {
        spec fn decoded(&self) -> Seq<u32> {
            choose|xs: Seq<u32>| self.list.represents(xs)
        }
        pub closed spec fn phrase_hits(&self, b: Cursor) -> nat {
            adjacent(self.decoded(), self.offset as int, b)
        }
        proof fn bound(&self, b: Cursor, i: int)
            requires self.valid(), self.offset <= i <= self.decoded().len(),
            ensures adjacent(self.decoded(),i,b) <= self.decoded().len() - i,
            decreases self.decoded().len() - i,
        {
            if i < self.decoded().len() { self.bound(b, i + 1); }
        }

        // Once the right head is no greater than the left head it cannot
        // be the successor of any left position still in play.
        proof fn discard_right(&self, i: int, b: Cursor, next: Cursor, advanced: bool)
            requires
                self.valid(), self.offset <= i <= self.decoded().len(),
                b.current <= self.current,
                forall|lo: u32, hi: u32| #[trigger] b.hits(lo,hi) <==>
                    (lo <= b.current <= hi || (advanced && next.hits(lo,hi))),
            ensures adjacent(self.decoded(),i,b) ==
                (if advanced { adjacent(self.decoded(),i,next) } else { 0nat }),
            decreases self.decoded().len() - i,
        {
            let xs = self.decoded();
            if i < xs.len() {
                assert(self.list.represents(xs));
                self.monotone(xs,i);
                if xs[i] < u32::MAX {
                    let t = (xs[i] + 1) as u32;
                    assert(b.hits(t,t) <==> advanced && next.hits(t,t));
                }
                self.discard_right(i + 1,b,next,advanced);
            }
        }
    }

    proof fn step_pair(orig: Seq<Cursor>, rows: Seq<Cursor>, best: u32,
        first: int, width: u32, updated: u32, next: Cursor, advanced: bool)
        requires
            rows.len() == 2, rows[0].valid(), rows[1].valid(), 0 <= first < 2,
            preserves(orig,rows,best), feasible(orig,best),
            width == rows[1-first].current - rows[first].current,
            updated == if width < best { width } else { best },
            forall|lo: u32, hi: u32| #[trigger] rows[first].hits(lo,hi) <==>
                (lo <= rows[first].current <= hi || (advanced && next.hits(lo,hi))),
        ensures
            feasible(orig,updated),
            advanced ==> preserves(orig,rows.update(first,next),updated),
            !advanced ==> optimal(orig,updated),
    {
        assert(ready(rows)) by {
            assert forall|j: int| 0 <= j < 2 implies #[trigger] rows[j].valid() by {
                if j == 0 {} else { assert(j == 1); }
            }
        }
        assert forall|j: int| 0 <= j < 2 implies
            rows[first].current <= #[trigger] rows[j].current <= rows[1-first].current by {
            if j == first {} else { assert(j == 1-first); }
        }
        if updated < best {
            viable(rows,first,1-first);
            assert(covers(orig,rows[first].current,rows[1-first].current));
        }
        eliminate(orig,rows,updated,first,1-first,next,advanced);
    }
}

/// Returns how many left positions are directly followed by a right one, and the closest distance.
///
/// Count adjacent pairs and find the closest pair in a single forward pass.
/// Both lists may contain duplicates. An overflowing gap ends its list. Each duplicate on the left
/// counts, but duplicates on the right do not add hits. The distance ignores order, and equals
/// [`minimum_span`] of the two cursors.
///
/// ```
/// use repo_reaper_position_kernel::{Cursor, PositionList, phrase_and_span};
///
/// let left = PositionList::from_positions(&[1, 5, 9]).unwrap();
/// let right = PositionList::from_positions(&[2, 6, 20]).unwrap();
/// let (left, right) = (Cursor::new(&left), Cursor::new(&right));
///
/// // 1-2 and 5-6 are adjacent in order.
/// assert_eq!(phrase_and_span(left, right), (2, 1));
/// // In the other order nothing follows directly, but the distance is the same.
/// assert_eq!(phrase_and_span(right, left), (0, 1));
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    requires left.valid(), right.valid(), left.left() < usize::MAX,
    ensures out.0 == left.phrase_hits(right),
        out.0 <= left.left() + 1,
        optimal(seq![left,right],out.1),
))]
pub fn phrase_and_span(left: Cursor<'_>, right: Cursor<'_>) -> (usize, u32) {
    let mut a = left;
    let mut b = right;
    let mut hits = 0;
    let mut best = u32::MAX;
    proof! {
        let rows = seq![left,right];
        left.head_hits(0,u32::MAX);
        right.head_hits(0,u32::MAX);
        assert forall|j: int| 0 <= j < rows.len() implies #[trigger] rows[j].hits(0,u32::MAX) by {
            if j == 0 {} else { assert(j == 1); }
        }
        assert(covers(rows,0,u32::MAX));
        assert(left.list.represents(left.decoded()));
        left.bound(right,left.offset as int);
    }
    #[cfg_attr(verus_only, verus_spec(
        invariant
            a.valid(), b.valid(),
            hits + a.phrase_hits(b) == left.phrase_hits(right),
            left.phrase_hits(right) <= left.left() + 1 <= usize::MAX,
            preserves(seq![left,right],seq![a,b],best),
            feasible(seq![left,right],best),
        decreases a.left() + b.left(),
    ))]
    loop {
        let x = a.position();
        let y = b.position();
        if y <= x {
            let width = x - y;
            let updated = if width < best { width } else { best };
            let mut next = b;
            let advanced = next.advance();
            proof! {
                a.discard_right(a.offset as int,b,next,advanced);
                step_pair(seq![left,right],seq![a,b],best,1,width,updated,next,advanced);
                assert(seq![a,b].update(1,next) =~= seq![a,next]);
            }
            if !advanced {
                return (hits, updated);
            }
            best = updated;
            b = next;
        } else {
            let width = y - x;
            let updated = if width < best { width } else { best };
            let mut next = a;
            let advanced = next.advance();
            proof! {
                step_pair(seq![left,right],seq![a,b],best,0,width,updated,next,advanced);
                assert(seq![a,b].update(0,next) =~= seq![next,b]);
                let xs = a.decoded();
                assert(a.list.represents(xs));
                assert(xs[a.offset as int] == x);
                let t = (x + 1) as u32;
                if width == 1 { b.head_hits(t,t); }
                else if b.hits(t,t) { b.head_below(t,t); }
                if advanced {
                    assert(next.decoded() == xs);
                } else {
                    assert(a.offset + 1 == xs.len());
                    assert(adjacent(xs,a.offset+1,b) == 0);
                }
                assert(a.phrase_hits(b) == (if width == 1 { 1nat } else { 0nat })
                    + (if advanced { next.phrase_hits(b) } else { 0nat }));
            }
            if width == 1 {
                hits += 1;
            }
            if !advanced {
                return (hits, updated);
            }
            best = updated;
            a = next;
        }
    }
}

#[cfg(test)]
mod borrowed_tests {
    use super::{Cursor, PositionSlice};

    #[test]
    fn an_overflowing_delta_cannot_wrap_back_to_an_earlier_position() {
        let view = PositionSlice::from_gaps(1, &[3, u32::MAX, 1]);
        assert_eq!(view.positions(), [1, 4]);
        let mut cursor = Cursor::from_slice(view);
        assert!(cursor.seek(4));
        assert!(!cursor.advance());
        assert_eq!(cursor.position(), 4);
    }
}
