//! Streaming positional queries over gap-encoded lists.

#[cfg(verus_only)]
use vstd::prelude::*;

use super::PositionList;

/// A first position and a borrowed run of deltas. The backing words can
/// belong to a standalone list or a row containing several adjacent lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PositionSlice<'a> {
    first: u32,
    gaps: &'a [u32],
}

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
        pub closed spec fn deltas(&self) -> Seq<u32> { self.gaps@ }
        pub closed spec fn represents(&self, xs: Seq<u32>) -> bool {
            &&& xs.len() == self.gaps.len() + 1
            &&& xs[0] == self.first
            &&& forall|i: int| 0 <= i < self.gaps.len() ==>
                xs[i] + #[trigger] self.gaps[i] == xs[i+1]
        }
    }
    proof fn same_positions(view: PositionSlice, xs: Seq<u32>, ys: Seq<u32>, i:int)
        requires view.represents(xs), view.represents(ys), 0 <= i < xs.len(),
        ensures xs[i] == ys[i],
        decreases i,
    {
        if i > 0 {
            same_positions(view, xs, ys, i - 1);
            assert(xs[i-1] + view.gaps[i-1] == xs[i]);
            assert(ys[i-1] + view.gaps[i-1] == ys[i]);
        }
    }

    impl<'a> Cursor<'a> {
        pub closed spec fn value(&self) -> u32 { self.current }
        pub closed spec fn left(&self) -> int {
            self.list.gaps.len() - self.offset
        }
        pub closed spec fn valid(&self) -> bool {
            &&& self.offset <= self.list.gaps.len()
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
                assert(xs[i - 1] + self.list.gaps[i - 1] == xs[i]);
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
    /// Borrow encoded positions without expanding or rescanning them. For
    /// malformed external data an overflowing delta ends the readable prefix.
    #[inline]
    #[cfg_attr(verus_only, verus_spec(view =>
        ensures view.start() == first, view.deltas() == gaps@,
            forall|xs: Seq<u32>| #[trigger] view.represents(xs) <==>
                xs.len() == gaps.len() + 1 && xs[0] == first &&
                forall|i:int| 0 <= i < gaps.len() ==> xs[i] + #[trigger] gaps[i] == xs[i+1],
    ))]
    pub fn from_gaps(first: u32, gaps: &'a [u32]) -> Self {
        Self { first, gaps }
    }

    #[inline]
    #[cfg_attr(verus_only, verus_spec(first => ensures first == self.start(),))]
    pub fn first(self) -> u32 {
        self.first
    }

    #[inline]
    #[cfg_attr(verus_only, verus_spec(gaps => ensures gaps@ == self.deltas(),))]
    pub fn gaps(self) -> &'a [u32] {
        self.gaps
    }

    #[cfg_attr(verus_only, verus_spec(result =>
        requires exists|xs: Seq<u32>| #[trigger] self.represents(xs),
        ensures forall|xs: Seq<u32>| #[trigger] self.represents(xs) ==> result@ == xs,
    ))]
    pub fn positions(&self) -> Vec<u32> {
        let mut out = Vec::new();
        let mut current = self.first;
        out.push(current);
        let mut i = 0;
        #[cfg_attr(verus_only, verus_spec(
            invariant
                i <= self.gaps.len(),
                exists|xs: Seq<u32>| #[trigger] self.represents(xs),
                forall|xs: Seq<u32>| #[trigger] self.represents(xs) ==>
                    out@ == xs.take(i + 1) && current == xs[i as int],
            decreases self.gaps.len() - i,
        ))]
        while i < self.gaps.len() {
            proof! {
                let xs = choose|xs: Seq<u32>| self.represents(xs);
                assert(current + self.gaps[i as int] == xs[i + 1]);
                assert forall|ys: Seq<u32>| #[trigger] self.represents(ys) implies
                    out@.push(ys[i + 1]) == ys.take(i + 2) by {
                    assert(out@.push(ys[i + 1]) =~= ys.take(i + 2));
                }
            }
            if self.gaps[i] > u32::MAX - current {
                return out;
            }
            current += self.gaps[i];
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
            assert(cursor.offset <= cursor.list.gaps.len());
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

    #[inline]
    #[cfg_attr(verus_only, verus_spec(out =>
        ensures out == self.value(),
    ))]
    pub fn position(&self) -> u32 {
        self.current
    }

    #[inline]
    #[cfg_attr(verus_only, verus_spec(advanced =>
        requires old(self).valid(),
        ensures
            final(self).valid(),
            advanced ==> final(self).left() == old(self).left() - 1,
            !advanced ==> *old(self) == *final(self),
            forall|lo: u32, hi: u32| #[trigger] old(self).hits(lo, hi) <==>
                (lo <= old(self).value() <= hi || (advanced && final(self).hits(lo,hi))),
    ))]
    pub fn advance(&mut self) -> bool {
        if self.offset == self.list.gaps.len() {
            return false;
        }
        proof! {
            let xs = choose|xs: Seq<u32>| self.list.represents(xs);
            assert(self.current + self.list.gaps[self.offset as int] == xs[self.offset + 1]);
            assert forall|xs: Seq<u32>| #[trigger] self.list.represents(xs) implies
                self.current + self.list.gaps[self.offset as int] == xs[self.offset + 1] by {}
        }
        let gap = self.list.gaps[self.offset];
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

    /// Discard positions below the target, retaining every possible future hit.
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
/// The cursor vector is scratch space and is advanced in place.
#[cfg_attr(verus_only, verus_spec(span =>
    requires ready(old(rows)@),
    ensures
        old(rows).len() == 0 ==> span.is_none(),
        old(rows).len() > 0 ==> (span matches Some(width) && optimal(old(rows)@, width)),
))]
pub fn minimum_span(rows: &mut Vec<Cursor<'_>>) -> Option<u32> {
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
