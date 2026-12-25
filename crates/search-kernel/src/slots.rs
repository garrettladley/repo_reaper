//! Map query IDs to consecutive row numbers in first-observation order.

#[cfg(verus_only)]
use vstd::prelude::*;

use crate::MAX_QUERY_TERMS;

const EMPTY: u8 = u8::MAX;

/// Consecutive row numbers for the query terms seen in one document.
///
/// Use a new value for each document. Its fixed size covers every ID below
/// [`MAX_QUERY_TERMS`].
///
/// ```
/// use repo_reaper_search_kernel::DocumentSlots;
///
/// // Count only the query terms that occur, with no empty rows.
/// let mut slots = DocumentSlots::new();
/// let mut counts = Vec::new();
/// for id in [90, 4, 90] {
///     let (row, new) = slots.assign(id);
///     if new {
///         counts.push(0);
///     }
///     counts[row] += 1;
/// }
/// assert_eq!(counts, [2, 1]);
/// ```
pub struct DocumentSlots {
    ids: [u8; MAX_QUERY_TERMS],
    used: u8,
}

#[cfg(verus_only)]
verus! {
    spec fn occupied(ids: Seq<u8>, n: int) -> int
        decreases n,
    {
        if n <= 0 { 0 }
        else { occupied(ids, n-1) + if ids[n-1] == EMPTY { 0int } else { 1int } }
    }

    proof fn empty_count(ids: Seq<u8>, n: int)
        requires 0 <= n <= ids.len(), forall|j:int| 0 <= j < n ==> #[trigger] ids[j] == EMPTY,
        ensures occupied(ids,n) == 0,
        decreases n,
    {
        if n != 0 { empty_count(ids,n-1); }
    }

    proof fn free_space(ids: Seq<u8>, i: int, n: int)
        requires 0 <= n <= ids.len(), 0 <= i < ids.len(), ids[i] == EMPTY,
        ensures occupied(ids,n) <= n, i < n ==> occupied(ids,n) < n,
        decreases n,
    {
        if n != 0 { free_space(ids,i,n-1); }
    }

    proof fn count_update(ids: Seq<u8>, i: int, n: int, row: u8)
        requires 0 <= n <= ids.len(), 0 <= i < ids.len(), ids[i] == EMPTY, row != EMPTY,
        ensures occupied(ids.update(i,row),n) == occupied(ids,n) + if i < n { 1int } else { 0int },
        decreases n,
    {
        if n != 0 { count_update(ids,i,n-1,row); }
    }

    impl DocumentSlots {
        pub closed spec fn count(&self) -> int { self.used as int }
        pub closed spec fn row(&self, i:int) -> Option<int> {
            if self.ids@[i] == EMPTY { None } else { Some(self.ids@[i] as int) }
        }
        pub closed spec fn valid(&self) -> bool {
            &&& self.used == occupied(self.ids@, MAX_QUERY_TERMS as int)
            &&& self.used <= MAX_QUERY_TERMS
            &&& forall|i:int| 0 <= i < MAX_QUERY_TERMS ==>
                (#[trigger] self.ids@[i] == EMPTY || self.ids@[i] < self.used)
            &&& forall|i:int,j:int| 0 <= i < j < MAX_QUERY_TERMS ==>
                (#[trigger] self.ids@[i] == EMPTY || self.ids@[i] != #[trigger] self.ids@[j])
        }
    }
}

#[cfg(not(verus_only))]
impl Default for DocumentSlots {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg_attr(verus_only, verus_verify)]
impl DocumentSlots {
    /// Creates a map with no rows assigned.
    ///
    /// ```
    /// use repo_reaper_search_kernel::DocumentSlots;
    ///
    /// let mut slots = DocumentSlots::new();
    /// assert_eq!(slots.assign(127), (0, true));
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(out =>
        ensures out.valid(), out.count() == 0,
            forall|i:int| 0 <= i < MAX_QUERY_TERMS ==> #[trigger] out.row(i).is_none(),
    ))]
    pub fn new() -> Self {
        let out = Self {
            ids: [EMPTY; MAX_QUERY_TERMS],
            used: 0,
        };
        proof! {
            crate::terms::query_capacity();
            empty_count(out.ids@, MAX_QUERY_TERMS as int);
        }
        out
    }

    /// Returns the local row and whether it must be appended to the document.
    ///
    /// Rows are 0-based and follow the order in which IDs are first seen. The query ID must
    /// come from the same bounded query dictionary.
    ///
    /// # Panics
    ///
    /// Panics if `slot` is at least [`MAX_QUERY_TERMS`].
    ///
    /// ```
    /// use repo_reaper_search_kernel::DocumentSlots;
    ///
    /// let mut slots = DocumentSlots::new();
    /// assert_eq!(slots.assign(9), (0, true));
    /// assert_eq!(slots.assign(4), (1, true));
    /// assert_eq!(slots.assign(9), (0, false));
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(out =>
        requires old(self).valid(), slot < MAX_QUERY_TERMS,
        ensures
            final(self).valid(),
            final(self).row(slot as int) == Some(out.0 as int),
            0 <= out.0 < final(self).count(),
            out.1 == old(self).row(slot as int).is_none(),
            out.1 ==> out.0 == old(self).count() && final(self).count() == old(self).count()+1,
            !out.1 ==> *final(self) == *old(self),
            forall|i:int| 0 <= i < MAX_QUERY_TERMS && i != slot ==>
                #[trigger] final(self).row(i) == old(self).row(i),
    ))]
    pub fn assign(&mut self, slot: usize) -> (usize, bool) {
        proof! { crate::terms::query_capacity(); }
        let prior = self.ids[slot];
        if prior != EMPTY {
            return (prior as usize, false);
        }
        let row = self.used;
        proof! {
            free_space(self.ids@, slot as int, MAX_QUERY_TERMS as int);
            count_update(self.ids@, slot as int, MAX_QUERY_TERMS as int, row);
        }
        self.ids[slot] = row;
        self.used += 1;
        (row as usize, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    quickcheck::quickcheck! {
        fn rows_agree_with_first_occurrence_order(input: Vec<u8>) -> bool {
            let mut slots = DocumentSlots::new();
            let mut seen = Vec::new();
            input.into_iter().all(|b| {
                let slot = usize::from(b) % MAX_QUERY_TERMS;
                let expected = match seen.iter().position(|&prior| prior == slot) {
                    Some(id) => (id, false),
                    None => {
                        seen.push(slot);
                        (seen.len() - 1, true)
                    }
                };
                slots.assign(slot) == expected
            })
        }
    }
}
