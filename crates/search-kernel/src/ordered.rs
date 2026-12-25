//! Ordered posting updates. Document IDs increase during bulk indexing.

#[cfg(verus_only)]
use vstd::prelude::*;

#[cfg(verus_only)]
verus! {
    pub open spec fn sorted<T>(rows: &[(u32, T)]) -> bool {
        forall|i: int, j: int| 0 <= i < j < rows.len() ==>
            #[trigger] rows[i].0 <= #[trigger] rows[j].0
    }

    pub open spec fn strict<T>(rows: Seq<(u32, T)>) -> bool {
        forall|i: int, j: int| 0 <= i < j < rows.len() ==>
            #[trigger] rows[i].0 < #[trigger] rows[j].0
    }
}

/// The insertion point before any equal keys, or the length if all keys are smaller.
///
/// Takes logarithmic time. `rows` must be in ascending key order and may repeat keys.
///
/// ```
/// use repo_reaper_search_kernel::lower_bound;
///
/// let rows = [(2, 'a'), (4, 'b'), (4, 'c'), (9, 'd')];
/// assert_eq!(lower_bound(&rows, 4), 1);
/// assert_eq!(lower_bound(&rows, 5), 3);
/// assert_eq!(lower_bound(&rows, 10), 4);
/// ```
#[cfg_attr(verus_only, verus_spec(result =>
    requires sorted(rows),
    ensures
        result <= rows.len(),
        forall|i: int| 0 <= i < result ==> #[trigger] rows[i].0 < key,
        forall|i: int| result <= i < rows.len() ==> #[trigger] rows[i].0 >= key,
))]
#[inline]
pub fn lower_bound<T>(rows: &[(u32, T)], key: u32) -> usize {
    let mut left = 0;
    let mut right = rows.len();
    #[cfg_attr(verus_only, verus_spec(
        invariant
            left <= right <= rows.len(),
            sorted(rows),
            forall|i: int| 0 <= i < left ==> #[trigger] rows[i].0 < key,
            forall|i: int| right <= i < rows.len() ==> #[trigger] rows[i].0 >= key,
        decreases right - left,
    ))]
    while left < right {
        let mid = left + (right - left) / 2;
        if rows[mid].0 < key {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    left
}

/// First pair of equal keys at or after the two offsets, as indexes into `a` and `b`.
///
/// If either index equals its list's length, there are no further pairs. To continue
/// after a match, advance both offsets by one. Both lists must be in ascending key order.
/// The scan is linear in the rows it passes.
///
/// ```
/// use repo_reaper_search_kernel::next_common;
///
/// let a = [(1, 'a'), (4, 'b'), (7, 'c')];
/// let b = [(2, 'w'), (4, 'x'), (7, 'y'), (9, 'z')];
/// assert_eq!(next_common(&a, &b, 0, 0), (1, 1));
/// assert_eq!(next_common(&a, &b, 2, 2), (2, 2));
/// // The first list is exhausted.
/// assert_eq!(next_common(&a, &b, 3, 3).0, a.len());
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(pair =>
    requires
        sorted(a), sorted(b),
        start_a <= a.len(), start_b <= b.len(),
    ensures
        start_a <= pair.0 <= a.len(), start_b <= pair.1 <= b.len(),
        pair.0 < a.len() && pair.1 < b.len() ==>
            a[pair.0 as int].0 == b[pair.1 as int].0,
        forall|p: int, q: int| start_a <= p < a.len() && start_b <= q < b.len() &&
            #[trigger] a[p].0 == #[trigger] b[q].0 ==> pair.0 <= p && pair.1 <= q,
))]
pub fn next_common<T>(
    a: &[(u32, T)],
    b: &[(u32, T)],
    start_a: usize,
    start_b: usize,
) -> (usize, usize) {
    let (mut i, mut j) = (start_a, start_b);
    #[cfg_attr(verus_only, verus_spec(
        invariant
            sorted(a), sorted(b),
            start_a <= i <= a.len(), start_b <= j <= b.len(),
            forall|p: int, q: int| start_a <= p < a.len() && start_b <= q < b.len() &&
                #[trigger] a[p].0 == #[trigger] b[q].0 ==> i <= p && j <= q,
        decreases a.len() - i, b.len() - j,
    ))]
    while i < a.len() && j < b.len() {
        if a[i].0 < b[j].0 {
            i += 1;
        } else if b[j].0 < a[i].0 {
            j += 1;
        } else {
            return (i, j);
        }
    }
    (i, j)
}

/// Replaces the row for an existing key or inserts a new one. Returns its index.
///
/// `rows` must be in strictly ascending key order and stays that way. A key above all
/// others is appended without a search, which suits bulk indexing. Inserting elsewhere
/// shifts the later rows.
///
/// ```
/// use repo_reaper_search_kernel::upsert;
///
/// let mut rows = vec![(1, "old"), (5, "five")];
/// assert_eq!(upsert(&mut rows, 3, "three"), 1);
/// assert_eq!(upsert(&mut rows, 1, "new"), 0);
/// assert_eq!(rows, [(1, "new"), (3, "three"), (5, "five")]);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(at =>
    requires
        strict(old(rows)@),
        old(rows).len() < usize::MAX,
    ensures
        strict(final(rows)@),
        at < final(rows).len(),
        final(rows)@[at as int] == (key, value),
        final(rows)@ == old(rows)@.insert(at as int, (key, value)) ||
            (at < old(rows).len() && old(rows)@[at as int].0 == key &&
                final(rows)@ == old(rows)@.update(at as int, (key, value))),
))]
pub fn upsert<T>(rows: &mut Vec<(u32, T)>, key: u32, value: T) -> usize {
    let len = rows.len();
    if len == 0 || rows[len - 1].0 < key {
        rows.push((key, value));
        proof! {
            assert(rows@ =~= old(rows)@.insert(len as int, (key, value)));
            assert forall|i: int, j: int| 0 <= i < j < rows.len() implies
                #[trigger] rows@[i].0 < #[trigger] rows@[j].0 by {
                if j == len && i < len - 1 {
                    assert(old(rows)@[i].0 < old(rows)@[len - 1].0);
                }
            }
        }
        return len;
    }
    let at = lower_bound(rows, key);
    if at < len && rows[at].0 == key {
        rows[at] = (key, value);
    } else {
        rows.insert(at, (key, value));
        proof! {
            assert forall|i: int, j: int| 0 <= i < j < rows.len() implies
                #[trigger] rows@[i].0 < #[trigger] rows@[j].0 by {
                if i == at && j > at + 1 {
                    assert(old(rows)@[at as int].0 < old(rows)@[j - 1].0);
                }
            }
        }
    }
    at
}

/// Removes the row for `key` and returns whether it was present.
///
/// A miss leaves the vector unchanged. `rows` must be in strictly ascending key order.
///
/// ```
/// use repo_reaper_search_kernel::remove;
///
/// let mut rows = vec![(1, 'a'), (3, 'b'), (5, 'c')];
/// assert!(remove(&mut rows, 3));
/// assert!(!remove(&mut rows, 4));
/// assert_eq!(rows, [(1, 'a'), (5, 'c')]);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(removed =>
    requires strict(old(rows)@),
    ensures
        strict(final(rows)@),
        forall|i: int| 0 <= i < final(rows).len() ==> #[trigger] final(rows)@[i].0 != key,
        removed ==> exists|i: int| 0 <= i < old(rows).len() &&
            #[trigger] old(rows)@[i].0 == key && final(rows)@ == old(rows)@.remove(i),
        !removed ==> final(rows)@ == old(rows)@,
))]
pub fn remove<T>(rows: &mut Vec<(u32, T)>, key: u32) -> bool {
    let at = lower_bound(rows, key);
    if at < rows.len() && rows[at].0 == key {
        rows.remove(at);
        proof! {
            assert(old(rows)@[at as int].0 == key);
            assert forall|i: int| 0 <= i < rows.len() implies #[trigger] rows@[i].0 != key by {
                if i >= at {
                    assert(old(rows)@[at as int].0 < old(rows)@[i + 1].0);
                }
            }
        }
        true
    } else {
        proof! {
            assert forall|i: int| 0 <= i < rows.len() implies #[trigger] rows@[i].0 != key by {
                if i > at {
                    assert(rows@[at as int].0 < rows@[i].0);
                }
            }
        }
        false
    }
}
