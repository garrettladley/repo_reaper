//! Canonicalize a long run of trigrams in place.

#[cfg(verus_only)]
use vstd::prelude::*;

use crate::Trigram;
#[cfg(verus_only)]
use crate::{proof::all_occur, spec::occurs};

// Every Unicode scalar fits in 21 bits. Putting the first scalar in the
// highest field preserves lexicographic order, including non-BMP scalars.
const RADIX: u64 = 2_097_152;

#[cfg(verus_only)]
verus! {
    pub(crate) closed spec fn packed(x: Trigram) -> int {
        (x.0[0] as int * RADIX + x.0[1] as int) * RADIX + x.0[2] as int
    }

    pub(crate) open spec fn window(text: Seq<char>, i: int) -> Trigram
        recommends 0 <= i && i + 2 < text.len(),
    {
        Trigram([text[i], text[i + 1], text[i + 2]])
    }

    pub(crate) proof fn lexicographic(x: Trigram, y: Trigram)
        ensures
            (packed(x) < packed(y)) == (x.0[0] < y.0[0] || (x.0[0] == y.0[0] &&
                (x.0[1] < y.0[1] || (x.0[1] == y.0[1] && x.0[2] < y.0[2])))),
    {}

    pub(crate) proof fn injective(x: Trigram, y: Trigram)
        requires packed(x) == packed(y),
        ensures x == y,
    {
        assert(x.0[0] == y.0[0]);
        assert(x.0[1] == y.0[1]);
        assert(x.0[2] == y.0[2]);
        assert(x.0 =~= y.0);
    }

    spec fn sorted(a: Seq<Trigram>) -> bool {
        forall|i: int, j: int| 0 <= i < j < a.len() ==>
            packed(#[trigger] a[i]) <= packed(#[trigger] a[j])
    }

    pub(crate) open spec fn strict(a: Seq<Trigram>) -> bool {
        forall|i: int, j: int| 0 <= i < j < a.len() ==>
            packed(#[trigger] a[i]) < packed(#[trigger] a[j])
    }

    pub(crate) proof fn inserted(a: Seq<Trigram>, i: int, x: Trigram)
        requires
            0 <= i <= a.len(),
            strict(a),
            forall|k: int| 0 <= k < i ==> packed(#[trigger] a[k]) < packed(x),
            i < a.len() ==> packed(x) < packed(a[i]),
        ensures
            strict(a.insert(i, x)),
            a.insert(i, x).to_set() == a.to_set().insert(x),
    {
        let b = a.insert(i, x);
        assert forall|j: int, k: int| 0 <= j < k < b.len() implies
            packed(#[trigger] b[j]) < packed(#[trigger] b[k]) by {
            if j == i && k > i + 1 {
                assert(packed(a[i]) < packed(a[k - 1]));
            }
        }
        assert(b.to_set() =~= a.to_set().insert(x)) by {
            assert forall|z: Trigram| #[trigger] b.contains(z) <==> a.contains(z) || x == z by {
                if b.contains(z) {
                    let j = choose|j: int| 0 <= j < b.len() && b[j] == z;
                    if j < i {
                        assert(a[j] == z);
                    } else if i < j {
                        assert(a[j - 1] == z);
                    }
                } else if x == z {
                    assert(b[i] == z);
                } else if a.contains(z) {
                    let j = choose|j: int| 0 <= j < a.len() && a[j] == z;
                    assert(b[if j < i { j } else { j + 1 }] == z);
                }
            }
        }
    }

    proof fn keep_occurrences(before: Seq<Trigram>, after: Seq<Trigram>)
        requires before.to_set() == after.to_set(),
        ensures forall|doc: Seq<char>| #[trigger] all_occur(before, doc) ==> all_occur(after, doc),
    {
        assert forall|doc: Seq<char>| #[trigger] all_occur(before, doc) implies all_occur(after, doc) by {
            assert forall|i: int| 0 <= i < after.len() implies occurs((#[trigger] after[i]).0@, doc) by {
                assert(after.contains(after[i]));
                assert(before.to_set().contains(after[i]));
                assert(before.contains(after[i]));
                let k = choose|k: int| 0 <= k < before.len() && before[k] == after[i];
            }
        }
    }
}

/// Append four consecutive windows with one capacity check.
#[inline]
#[cfg_attr(verus_only, verus_spec(
    requires
        i + 5 < text.len(),
        all_occur(old(rows)@, text@),
        forall|k: int| 0 <= k < i ==> old(rows)@.to_set().contains(#[trigger] window(text@, k)),
    ensures
        final(rows).len() == old(rows).len() + 4,
        all_occur(final(rows)@, text@),
        forall|k: int| 0 <= k < i + 4 ==> final(rows)@.to_set().contains(#[trigger] window(text@, k)),
))]
pub(crate) fn append_four(rows: &mut Vec<Trigram>, text: &[char], i: usize) {
    let (a, b, c) = (text[i], text[i + 1], text[i + 2]);
    let (d, e, f) = (text[i + 3], text[i + 4], text[i + 5]);
    rows.extend_from_slice(&[
        Trigram([a, b, c]),
        Trigram([b, c, d]),
        Trigram([c, d, e]),
        Trigram([d, e, f]),
    ]);
    proof! {
        let n = old(rows).len() as int;
        assert forall|j: int| n <= j < n + 4 implies
            #[trigger] rows@[j] == window(text@, i + j - n) by {
            assert(j == n || j == n + 1 || j == n + 2 || j == n + 3);
        }
        assert forall|j: int| 0 <= j < rows.len() implies occurs((#[trigger] rows@[j]).0@, text@) by {
            if j >= n {
                crate::proof::occurs_at(rows@[j].0@, text@, i + j - n);
            }
        }
        assert forall|k: int| 0 <= k < i + 4 implies rows@.to_set().contains(#[trigger] window(text@, k)) by {
            if k < i {
                assert(old(rows)@.contains(window(text@, k)));
                let j = choose|j: int| 0 <= j < n && old(rows)@[j] == window(text@, k);
                assert(rows@[j] == window(text@, k));
            } else {
                assert(rows@[n + k - i] == window(text@, k));
            }
            assert(rows@.contains(window(text@, k)));
        }
    }
}

#[cfg_attr(verus_only, verus_spec(result =>
    ensures result as int == packed(*x),
))]
#[inline]
fn key(x: &Trigram) -> u64 {
    (x.0[0] as u64 * RADIX + x.0[1] as u64) * RADIX + x.0[2] as u64
}

#[cfg_attr(verus_only, verus_spec(
    ensures
        final(a)@.to_set() == old(a)@.to_set(),
        strict(final(a)@),
        forall|doc: Seq<char>| #[trigger] all_occur(old(a)@, doc) ==> all_occur(final(a)@, doc),
))]
pub(crate) fn canonicalize(a: &mut Vec<Trigram>) {
    a.sort_unstable_by_key(key);
    proof! {
        assert forall|i: int, j: int| 0 <= i < j < a.len()
            implies packed(#[trigger] a@[i]) <= packed(#[trigger] a@[j]) by {
            assert(call_ensures(key, (&a@[i],), packed(a@[i]) as u64));
            assert(call_ensures(key, (&a@[j],), packed(a@[j]) as u64));
        }
        assert(a@.to_set() =~= old(a)@.to_set()) by {
            assert forall|x: Trigram| #[trigger] a@.contains(x) <==> #[trigger] old(a)@.contains(x) by {
                vstd::seq_lib::to_multiset_contains(a@, x);
                vstd::seq_lib::to_multiset_contains(old(a)@, x);
            }
        }
    }
    compact(a);
    proof! {
        keep_occurrences(old(a)@, a@);
    }
}

#[cfg_attr(verus_only, verus_spec(
    requires sorted(old(a)@),
    ensures final(a)@.to_set() == old(a)@.to_set(), strict(final(a)@),
))]
fn compact(a: &mut Vec<Trigram>) {
    if a.len() < 2 {
        return;
    }
    let mut write = 1;
    let mut read = 1;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            a.len() == old(a).len(),
            1 <= write <= read <= a.len(),
            sorted(old(a)@),
            strict(a@.take(write as int)),
            a@.take(write as int).to_set() == old(a)@.take(read as int).to_set(),
            a@[write - 1] == old(a)@[read - 1],
            forall|i: int| read <= i < a.len() ==> #[trigger] a@[i] == old(a)@[i],
        decreases a.len() - read,
    ))]
    while read < a.len() {
        let x = a[read];
        proof! {
            assert(x == old(a)@[read as int]);
            assert(old(a)@.take(read + 1) =~= old(a)@.take(read as int).push(x));
            old(a)@.take(read as int).lemma_push_to_set_commute(x);
            assert(a@.update(write as int, x).take(write as int) =~= a@.take(write as int));
            if packed(a@[write - 1]) == packed(x) {
                injective(a@[write - 1], x);
                assert(a@.take(write as int)[write - 1] == x);
                assert(a@.take(write as int).contains(x));
                assert(a@.take(write as int).to_set() =~= old(a)@.take(read + 1).to_set());
            }
        }
        if key(&a[write - 1]) != key(&x) {
            a[write] = x;
            proof! {
                let before = a@.take(write as int);
                assert(a@.take(write + 1) =~= before.push(x));
                before.lemma_push_to_set_commute(x);
                assert forall|i: int| 0 <= i < before.len() implies packed(#[trigger] before[i]) < packed(x) by {
                    if i + 1 < before.len() {
                        assert(packed(before[i]) < packed(before[before.len() - 1]));
                    }
                }
            }
            write += 1;
        }
        read += 1;
    }
    a.truncate(write);
    proof! {
        assert(old(a)@.take(read as int) =~= old(a)@);
    }
}
