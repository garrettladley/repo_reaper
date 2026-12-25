//! Nearest dominating pair weights for sparse substring indexing.

#[cfg(verus_only)]
use vstd::prelude::*;

#[cfg(verus_only)]
verus! {
    pub open spec fn nearest(w: Seq<u32>, i: int, p: int) -> bool {
        &&& 0 <= p <= i < w.len()
        &&& p > 0 ==> w[p - 1] >= w[i]
        &&& forall|k: int| p <= k < i ==> #[trigger] w[k] < w[i]
    }

    pub open spec fn sparse(w: Seq<u32>, i: int, j: int) -> bool {
        &&& 0 <= i <= j < w.len()
        &&& forall|k: int| i < k < j ==> #[trigger] w[k] < w[i] && w[k] < w[j]
    }

    /// For unequal edge weights, only the smaller endpoint needs to see
    /// the larger one. Equal endpoints are emitted once from the right.
    pub proof fn endpoints(w: Seq<u32>, rev: Seq<u32>, i: int, j: int, left: int, right: int)
        requires
            0 <= i < j < w.len(),
            rev.len() == w.len(),
            forall|k: int| 0 <= k < rev.len() ==> #[trigger] rev[k] == w[w.len() - 1 - k],
            nearest(w, j, left),
            nearest(rev, rev.len() - 1 - i, right),
        ensures
            sparse(w,i,j) <==> (left == i + 1 || (w[i] < w[j] && right == w.len() - j)),
    {
        let n = w.len();
        assert(rev[n-1-i] == w[i]);
        assert(rev[n-1-j] == w[j]);
        if sparse(w,i,j) {
            if w[i] >= w[j] {
                if left > i + 1 { assert(w[left-1] < w[j]); }
            } else if right > n - j {
                assert(rev[right-1] == w[n-right]);
                assert(w[n-right] < w[i]);
            }
        }
        if left == i + 1 || (w[i] < w[j] && right == n - j) {
            assert forall|k: int| i < k < j implies #[trigger] w[k] < w[i] && w[k] < w[j] by {
                if left != i + 1 { assert(rev[n-1-k] == w[k]); }
            }
        }
    }
}

/// Links each weight to the nearest preceding one that is at least as large.
///
/// Each entry is one plus that weight's index, or zero if there is none. The links form a
/// decreasing stack. Each backward jump pops one item, so the entire pass takes linear
/// time.
///
/// ```
/// use repo_reaper_search_kernel::previous_at_least;
///
/// // 2 and the first 3 link to the 5 at index 0. The second 3 links to its equal at index 2.
/// assert_eq!(previous_at_least(&[5, 2, 3, 3, 7]), [0, 1, 1, 3, 0]);
/// ```
#[cfg_attr(verus_only, verus_spec(out =>
    ensures out.len() == weights.len(),
        forall|i: int| 0 <= i < out.len() ==> nearest(weights@,i,#[trigger] out@[i] as int),
))]
pub fn previous_at_least(weights: &[u32]) -> Vec<usize> {
    let mut links = Vec::<usize>::with_capacity(weights.len());
    let mut i = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            links.len() == i <= weights.len(),
            forall|j: int| 0 <= j < i ==> nearest(weights@,j,#[trigger] links@[j] as int),
        decreases weights.len() - i,
    ))]
    while i < weights.len() {
        let mut p = i;
        #[cfg_attr(verus_only, verus_spec(
            invariant
                p <= i < weights.len(), links.len() == i,
                forall|j: int| 0 <= j < i ==> nearest(weights@,j,#[trigger] links@[j] as int),
                forall|k: int| p <= k < i ==> #[trigger] weights[k] < weights[i as int],
            decreases p,
        ))]
        while p > 0 && weights[p - 1] < weights[i] {
            proof! {
                assert(nearest(weights@,p-1,links@[p-1] as int));
                assert forall|k: int| links@[p-1] <= k < i implies
                    #[trigger] weights[k] < weights[i as int] by {
                    if k < p-1 {assert(weights[k] < weights[p-1]);}
                }
            }
            p = links[p - 1];
        }
        proof! { assert(nearest(weights@,i as int,p as int)); }
        links.push(p);
        i += 1;
    }
    links
}
