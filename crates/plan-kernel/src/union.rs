//! Merge sorted conjunctions without shifting the existing list for every key.

#[cfg(verus_only)]
use vstd::prelude::*;

use crate::{Trigram, precedes};
#[cfg(verus_only)]
use crate::{
    proof::all_occur,
    trigrams::{injective, packed, strict},
};

#[cfg(verus_only)]
verus! {
    pub(crate) proof fn take_one(a: Seq<Trigram>, i: int)
        requires 0 <= i < a.len(),
        ensures a.take(i + 1).to_set() == a.take(i).to_set().insert(a[i]),
    {
        assert(a.take(i+1) =~= a.take(i).push(a[i]));
        a.take(i).lemma_push_to_set_commute(a[i]);
    }
}

#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out@.to_set() == a@.to_set().union(b@.to_set()),
        strict(a@) && strict(b@) ==> strict(out@),
        forall|doc: Seq<char>| #[trigger] all_occur(a@, doc) && all_occur(b@, doc)
            ==> all_occur(out@, doc),
))]
pub(crate) fn merge(a: &[Trigram], b: &[Trigram]) -> Vec<Trigram> {
    let mut out = Vec::with_capacity(a.len().saturating_add(b.len()));
    let mut i = 0;
    let mut j = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            i <= a.len(), j <= b.len(),
            out@.to_set() == a@.take(i as int).to_set().union(b@.take(j as int).to_set()),
            strict(a@) && strict(b@) ==> strict(out@),
            strict(a@) && strict(b@) ==> forall|k: int| 0 <= k < out.len() ==>
                (i < a.len() ==> packed(#[trigger] out@[k]) < packed(a[i as int])) &&
                (j < b.len() ==> packed(out@[k]) < packed(b[j as int])),
            forall|doc: Seq<char>| #[trigger] all_occur(a@, doc) && all_occur(b@, doc)
                ==> all_occur(out@, doc),
        decreases a.len() - i + b.len() - j,
    ))]
    while i < a.len() || j < b.len() {
        if j == b.len() || (i < a.len() && precedes(&a[i], &b[j])) {
            proof! {
                take_one(a@, i as int);
                out@.lemma_push_to_set_commute(a[i as int]);
            }
            out.push(a[i]);
            i += 1;
        } else {
            let next = b[j];
            proof! {
                take_one(b@, j as int);
                out@.lemma_push_to_set_commute(next);
            }
            if i < a.len() && !precedes(&next, &a[i]) {
                proof! {
                    injective(a[i as int], next);
                    take_one(a@, i as int);
                }
                i += 1;
            }
            out.push(next);
            j += 1;
        }
        proof! {
            assert(out@.to_set() =~= a@.take(i as int).to_set().union(b@.take(j as int).to_set()));
        }
    }
    proof! {
        assert(a@.take(i as int) =~= a@);
        assert(b@.take(j as int) =~= b@);
    }
    out
}
