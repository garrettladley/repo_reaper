//! A fixed number of buckets for short query vocabularies. Every hit
//! requires exact string equality. Collisions follow decreasing entry IDs.

#[cfg(verus_only)]
use vstd::{prelude::*, string::StringSliceAdditionalSpecFns};

/// The most entries a [`QueryTerms`] can hold. Entry IDs are below this limit.
pub const MAX_QUERY_TERMS: usize = 128;
/// The most weighted terms used to choose a passage. Equal to [`MAX_QUERY_TERMS`].
pub const MAX_PASSAGE_TERMS: usize = MAX_QUERY_TERMS;
const NONE: u8 = u8::MAX;

struct Entry<'a> {
    word: &'a str,
    weight: u16,
    next: u8,
}

/// A small dictionary from query terms to IDs and weights.
///
/// It borrows its terms and holds at most [`MAX_QUERY_TERMS`]. Lookups compare whole
/// strings, so a hit is always exact.
///
/// ```
/// use repo_reaper_search_kernel::QueryTerms;
///
/// let mut terms = QueryTerms::with_capacity(2);
/// assert!(terms.push("parse", 30));
/// assert!(terms.push("token", 12));
/// assert_eq!(terms.get("token"), Some((1, 12)));
/// assert_eq!(terms.get("tokens"), None);
/// assert_eq!(terms.total(), 42);
/// ```
pub struct QueryTerms<'a> {
    heads: [u8; 256],
    entries: Vec<Entry<'a>>,
    total: i32,
}

#[cfg(verus_only)]
verus! {
    pub proof fn query_capacity()
        ensures MAX_QUERY_TERMS == 128,
    {}

    spec fn key(word: &str) -> u8 { signature(word.spec_bytes()) }

    #[verifier::opaque]
    spec fn signature(bytes: Seq<u8>) -> u8 {
        (if bytes.len() == 0 { 0u8 } else { bytes[0] })
            ^ (((bytes.len() % 256) * 157 % 256) as u8)
    }

    // A chain starts at the largest index with this key below the bound.
    spec fn newest(rows: Seq<Entry>, bucket: u8, bound: int, head: u8) -> bool {
        &&& head == NONE || (head < bound && key(rows[head as int].word) == bucket)
        &&& forall|i:int| 0 <= i < bound && key(#[trigger] rows[i].word) == bucket ==>
            head != NONE && i <= head
    }

    spec fn sum_weights(rows: Seq<Entry>) -> int
        decreases rows.len(),
    {
        if rows.len() == 0 { 0 }
        else { sum_weights(rows.drop_last()) + rows.last().weight }
    }

    impl<'a> QueryTerms<'a> {
        pub closed spec fn weight_sum(&self) -> int { sum_weights(self.entries@) }
        pub closed spec fn length(&self) -> int { self.entries.len() as int }
        pub closed spec fn item(&self, i:int) -> (Seq<char>, u16) {
            (self.entries@[i].word@, self.entries@[i].weight)
        }
        pub closed spec fn valid(&self) -> bool {
            &&& self.entries.len() <= MAX_PASSAGE_TERMS
            &&& 0 <= self.total <= self.entries.len() * u16::MAX
            &&& self.total == sum_weights(self.entries@)
            &&& forall|b:int| 0 <= b < 256 ==>
                newest(self.entries@, b as u8, self.entries.len() as int, #[trigger] self.heads@[b])
            &&& forall|i:int| 0 <= i < self.entries.len() ==>
                newest(self.entries@, key(#[trigger] self.entries@[i].word), i, self.entries@[i].next)
        }
    }
}

#[inline]
#[cfg_attr(verus_only, verus_spec(out => ensures out == key(word),))]
fn bucket(word: &str) -> u8 {
    proof! { reveal(signature); }
    let bytes = word.as_bytes();
    let first = if bytes.is_empty() { 0 } else { bytes[0] };
    first ^ ((bytes.len() % 256) as u8).wrapping_mul(157)
}

#[cfg_attr(verus_only, verus_verify)]
impl<'a> QueryTerms<'a> {
    /// Creates an empty dictionary with space for `capacity` terms.
    ///
    /// The value only sizes the allocation. The dictionary can grow past it, up to
    /// [`MAX_QUERY_TERMS`], and never reserves more than that.
    ///
    /// ```
    /// use repo_reaper_search_kernel::QueryTerms;
    ///
    /// let mut terms = QueryTerms::with_capacity(0);
    /// assert_eq!(terms.get("parse"), None);
    /// assert!(terms.push("parse", 1));
    /// assert_eq!(terms.get("parse"), Some((0, 1)));
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(out =>
        ensures out.valid(), out.length() == 0,
    ))]
    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.min(MAX_PASSAGE_TERMS);
        Self {
            heads: [NONE; 256],
            entries: Vec::with_capacity(cap),
            total: 0,
        }
    }

    /// Adds a term and assigns it the next zero-based ID.
    ///
    /// Returns `false` if the table already holds [`MAX_PASSAGE_TERMS`] entries, leaving them
    /// unchanged. Repeating a term uses another entry, and [`get`](Self::get) then finds the
    /// new one.
    ///
    /// ```
    /// use repo_reaper_search_kernel::{MAX_PASSAGE_TERMS, QueryTerms};
    ///
    /// let mut terms = QueryTerms::with_capacity(MAX_PASSAGE_TERMS);
    /// for _ in 0..MAX_PASSAGE_TERMS {
    ///     assert!(terms.push("parse", 1));
    /// }
    /// assert!(!terms.push("token", 1));
    /// assert_eq!(terms.get("token"), None);
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(ok =>
        requires old(self).valid(),
        ensures
            final(self).valid(),
            ok == (old(self).length() < MAX_PASSAGE_TERMS),
            !ok ==> *final(self) == *old(self),
            ok ==> final(self).length() == old(self).length() + 1,
            ok ==> final(self).item(old(self).length()) == (word@, weight),
            ok ==> final(self).weight_sum() == old(self).weight_sum() + weight,
            forall|i:int| 0 <= i < old(self).length() ==>
                #[trigger] final(self).item(i) == old(self).item(i),
    ))]
    pub fn push(&mut self, word: &'a str, weight: u16) -> bool {
        let id = self.entries.len();
        if id == MAX_PASSAGE_TERMS {
            return false;
        }
        let slot = bucket(word) as usize;
        let next = self.heads[slot];
        // The new entry must link to the newest one in its bucket.
        proof! { assert(newest(old(self).entries@, slot as u8, id as int, next)); }
        self.heads[slot] = id as u8;
        self.entries.push(Entry { word, weight, next });
        self.total += i32::from(weight);
        proof! {
            assert(self.entries@.drop_last() =~= old(self).entries@);
            reveal_with_fuel(sum_weights, 2);
            assert forall|b:int| 0 <= b < 256 implies
                newest(self.entries@, b as u8, self.entries.len() as int, #[trigger] self.heads@[b]) by {
                if b != slot {
                    assert(newest(old(self).entries@, b as u8, id as int, old(self).heads@[b]));
                }
            }
            assert forall|i:int| 0 <= i < self.entries.len() implies
                newest(self.entries@, key(#[trigger] self.entries@[i].word), i, self.entries@[i].next) by {
                if i == id {
                    assert(newest(old(self).entries@, slot as u8, i, next));
                } else {
                    assert(newest(old(self).entries@, key(old(self).entries@[i].word), i, old(self).entries@[i].next));
                }
            }
        }
        true
    }

    /// Returns the sum of all entry weights, counting repeated terms each time.
    ///
    /// ```
    /// use repo_reaper_search_kernel::QueryTerms;
    ///
    /// let mut terms = QueryTerms::with_capacity(2);
    /// terms.push("parse", 30);
    /// terms.push("parse", 5);
    /// assert_eq!(terms.total(), 35);
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(sum =>
        requires self.valid(),
        ensures sum == self.weight_sum(),
    ))]
    pub fn total(&self) -> i32 {
        self.total
    }

    /// Returns the ID and weight of the last insertion of this exact term, if any.
    ///
    /// ```
    /// use repo_reaper_search_kernel::QueryTerms;
    ///
    /// let mut terms = QueryTerms::with_capacity(3);
    /// terms.push("parse", 30);
    /// terms.push("token", 12);
    /// terms.push("parse", 5);
    /// assert_eq!(terms.get("parse"), Some((2, 5)));
    /// assert_eq!(terms.get("Parse"), None);
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(out =>
        requires self.valid(),
        ensures
            out matches Some((i, weight)) ==> i < self.length() && self.item(i as int) == (term@, weight),
            forall|j:int| 0 <= j < self.length() && #[trigger] self.item(j).0 == term@ ==>
                (out matches Some((i, _)) && j <= i),
    ))]
    pub fn get(&self, term: &str) -> Option<(usize, u16)> {
        let slot = bucket(term);
        let mut id = self.heads[slot as usize];
        #[cfg_attr(verus_only, verus_spec(
            invariant
                self.valid(), slot == key(term),
                id == NONE || (id < self.entries.len() && key(self.entries@[id as int].word) == slot),
                forall|i:int| 0 <= i < self.entries.len() && #[trigger] self.entries@[i].word@ == term@ ==>
                    id != NONE && i <= id,
            decreases if id == NONE { 0int } else { id + 1 },
        ))]
        while id != NONE {
            let entry = &self.entries[id as usize];
            if entry.word == term {
                return Some((id as usize, entry.weight));
            }
            proof! {
                assert(newest(self.entries@, slot, id as int, entry.next));
            }
            id = entry.next;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_word_in_a_full_collision_chain_is_reachable() {
        let keys: Vec<_> = (0..=MAX_PASSAGE_TERMS)
            .map(|i| format!("δ{i:04}"))
            .collect();
        assert!(keys.iter().all(|word| bucket(word) == bucket(&keys[0])));
        let mut terms = QueryTerms::with_capacity(usize::MAX);
        for (i, word) in keys.iter().enumerate() {
            assert_eq!(terms.push(word, u16::MAX), i < MAX_PASSAGE_TERMS);
        }
        assert_eq!(
            terms.total(),
            MAX_PASSAGE_TERMS as i32 * i32::from(u16::MAX)
        );
        for (i, word) in keys.iter().enumerate() {
            assert_eq!(
                terms.get(word),
                (i < MAX_PASSAGE_TERMS).then_some((i, u16::MAX))
            );
        }
        assert_eq!(terms.get("δ9999"), None);
    }

    quickcheck::quickcheck! {
        fn last_exact_insertion_matches_linear_search(items: Vec<(String, u16)>, probe: String) -> bool {
            let mut terms = QueryTerms::with_capacity(items.len());
            for (i, (word, weight)) in items.iter().enumerate() {
                if terms.push(word, *weight) != (i < MAX_PASSAGE_TERMS) { return false; }
            }
            let kept = &items[..items.len().min(MAX_PASSAGE_TERMS)];
            if terms.total() != kept.iter().map(|(_, w)| i32::from(*w)).sum::<i32>() {
                return false;
            }
            items.iter().map(|(w,_)| w).chain(std::iter::once(&probe)).all(|word| {
                terms.get(word) == kept.iter().enumerate().rev()
                    .find_map(|(i,(k,w))| (word == k).then_some((i,*w)))
            })
        }
    }
}
