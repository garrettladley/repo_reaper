//! A repeated span contributes no new trigrams, even when it overlaps
//! its source. Leave the last two characters for windows crossing the join.

#[cfg(verus_only)]
use vstd::prelude::*;

#[cfg(verus_only)]
use crate::{Trigram, trigrams::window};

#[cfg(verus_only)]
verus! {
    // A window at i in the repeated span has a copy at i - distance. If that
    // copy is itself inside the span, the induction hypothesis covers it.
    pub(crate) proof fn covered(text: Seq<char>, start: int, end: int, distance: int, seen: Set<Trigram>)
        requires
            0 < distance <= start <= end <= text.len() - 2,
            forall|k: int| 0 <= k < start ==> seen.contains(#[trigger] window(text, k)),
            forall|k: int| start <= k < end ==> #[trigger] window(text, k) == window(text, k - distance),
        ensures forall|k: int| 0 <= k < end ==> seen.contains(#[trigger] window(text, k)),
        decreases end - start,
    {
        if start < end {
            covered(text, start, end - 1, distance, seen);
            assert(window(text, end - 1) == window(text, end - 1 - distance));
        }
    }
}

/// Stay on the scalar path if one of the next three windows might
/// begin a run. This only controls batching, never which windows we emit.
#[inline]
#[cfg_attr(verus_only, verus_spec(
    requires base <= start, start + 6 < text.len(),
))]
pub(crate) fn near(text: &[char], start: usize, base: usize) -> bool {
    let head = &text[base..base + 4];
    head == &text[start + 1..start + 5]
        || head == &text[start + 2..start + 6]
        || head == &text[start + 3..start + 7]
}

#[inline]
#[cfg_attr(verus_only, verus_spec(end =>
    requires base <= start, start + 2 < text.len(),
    ensures
        start <= end <= text.len() - 2,
        start == base ==> end == start,
        forall|k: int| start <= k < end ==> #[trigger] window(text@, k) == window(text@, k - start + base),
))]
pub(crate) fn repeat_end(text: &[char], start: usize, base: usize) -> usize {
    if start == base || text.len() - start < 4 || text[start..start + 4] != text[base..base + 4] {
        return start;
    }
    let mut count = 4;
    proof! {
        assert(text@.subrange(start as int, start + 4) == text@.subrange(base as int, base + 4));
        assert forall|i: int| base <= i < base + 4 implies #[trigger] text[i] == text[start + i - base] by {
            assert(text@.subrange(base as int, base + 4)[i - base] == text@.subrange(start as int, start + 4)[i - base]);
        }
    }
    #[cfg_attr(verus_only, verus_spec(
        invariant
            base < start, 3 <= count <= text.len() - start,
            forall|i: int| base <= i < base + count ==> #[trigger] text[i] == text[start + i - base],
        decreases text.len() - count,
    ))]
    while text.len() - start - count >= 16 {
        let left = &text[base + count..base + count + 16];
        let right = &text[start + count..start + count + 16];
        if left != right {
            break;
        }
        proof! {
            assert(left@ == right@);
            assert forall|i: int| base + count <= i < base + count + 16 implies #[trigger] text[i] == text[start + i - base] by {
                assert(left[i - base - count] == right[i - base - count]);
            }
        }
        count += 16;
    }
    #[cfg_attr(verus_only, verus_spec(
        invariant
            base < start, 3 <= count <= text.len() - start,
            forall|i: int| base <= i < base + count ==> #[trigger] text[i] == text[start + i - base],
        decreases text.len() - count,
    ))]
    while count < text.len() - start && text[base + count] == text[start + count] {
        count += 1;
    }
    proof! {
        assert forall|k: int| start <= k < start + count - 2 implies
            #[trigger] window(text@, k) == window(text@, k - start + base) by {
            assert(text[k - start + base] == text[k]);
            assert(text[k - start + base + 1] == text[k + 1]);
            assert(text[k - start + base + 2] == text[k + 2]);
        }
    }
    start + count - 2
}
