//! A repeated prefix contributes no new trigrams, even when it overlaps
//! its source. Leave the last two characters for windows crossing the join.

#[cfg(verus_only)]
use vstd::prelude::*;

#[cfg(verus_only)]
use crate::{Trigram, trigrams::window};

#[cfg(verus_only)]
verus! {
    // A window at i in the repeated span has a copy at i - start. If that
    // copy is itself inside the span, the induction hypothesis covers it.
    pub(crate) proof fn covered(text: Seq<char>, start: int, end: int, seen: Set<Trigram>)
        requires
            0 < start <= end <= text.len() - 2,
            forall|k: int| 0 <= k < start ==> seen.contains(#[trigger] window(text, k)),
            forall|k: int| start <= k < end ==> #[trigger] window(text, k) == window(text, k - start),
        ensures forall|k: int| 0 <= k < end ==> seen.contains(#[trigger] window(text, k)),
        decreases end - start,
    {
        if start < end {
            covered(text, start, end - 1, seen);
            assert(window(text, end - 1) == window(text, end - 1 - start));
        }
    }
}

#[inline]
#[cfg_attr(verus_only, verus_spec(end =>
    requires start + 2 < text.len(),
    ensures
        start <= end <= text.len() - 2,
        start == 0 ==> end == 0,
        forall|k: int| start <= k < end ==> #[trigger] window(text@, k) == window(text@, k - start),
))]
pub(crate) fn repeat_end(text: &[char], start: usize) -> usize {
    if start == 0 || text[start..start + 3] != text[..3] {
        return start;
    }
    let mut count = 3;
    proof! {
        assert(text@.subrange(start as int, start + 3) == text@.subrange(0, 3));
        assert forall|i: int| 0 <= i < 3 implies #[trigger] text[i] == text[start + i] by {
            assert(text@.subrange(0, 3)[i] == text@.subrange(start as int, start + 3)[i]);
        }
    }
    #[cfg_attr(verus_only, verus_spec(
        invariant
            0 < start, 3 <= count <= text.len() - start,
            forall|i: int| 0 <= i < count ==> #[trigger] text[i] == text[start + i],
        decreases text.len() - count,
    ))]
    while text.len() - start - count >= 16 {
        let left = &text[count..count + 16];
        let right = &text[start + count..start + count + 16];
        if left != right {
            break;
        }
        proof! {
            assert(left@ == right@);
            assert forall|i: int| count <= i < count + 16 implies #[trigger] text[i] == text[start + i] by {
                assert(left[i - count] == right[i - count]);
            }
        }
        count += 16;
    }
    #[cfg_attr(verus_only, verus_spec(
        invariant
            0 < start, 3 <= count <= text.len() - start,
            forall|i: int| 0 <= i < count ==> #[trigger] text[i] == text[start + i],
        decreases text.len() - count,
    ))]
    while count < text.len() - start && text[count] == text[start + count] {
        count += 1;
    }
    proof! {
        assert forall|k: int| start <= k < start + count - 2 implies
            #[trigger] window(text@, k) == window(text@, k - start) by {
            assert(text[k - start] == text[k]);
            assert(text[k - start + 1] == text[k + 1]);
            assert(text[k - start + 2] == text[k + 2]);
        }
    }
    start + count - 2
}
