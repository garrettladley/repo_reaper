//! A cheap rejection test for known query vocabularies. A hit always
//! requires an exact comparison because distinct tokens can share a bit.

#[cfg(verus_only)]
use vstd::prelude::*;

use crate::record_bit;

/// A fixed-size set of words that can answer "maybe" but never misses a member.
///
/// It keeps only each word's first byte and its byte length modulo 16.
///
/// ```
/// use repo_reaper_search_kernel::TermMask;
///
/// let mask: TermMask = ["parse", "token"].into_iter().collect();
/// assert!(mask.may_contain(b"token"));
/// assert!(!mask.may_contain(b"lexer"));
/// ```
pub struct TermMask {
    rows: [u16; 256],
}

#[cfg(verus_only)]
verus! {
    pub open spec fn row(word: Seq<u8>) -> int {
        if word.len() == 0 { 0 } else { word[0] as int }
    }

    impl TermMask {
        pub closed spec fn bit(&self, first: int, len: u16) -> bool {
            crate::mask::set(self.rows@[first], len)
        }
        pub open spec fn permits(&self, word: Seq<u8>) -> bool {
            self.bit(row(word), (word.len() % 16) as u16)
        }
    }

    proof fn keep_previous(before: TermMask, after: TermMask, word: Seq<u8>)
        requires
            before.permits(word),
            forall|i:int,n:u16| 0 <= i < 256 && n < 16 && #[trigger] before.bit(i,n) ==> after.bit(i,n),
        ensures after.permits(word),
    {
        assert(0 <= row(word) < 256);
    }
}

#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures out.0 == row(word@), out.0 < 256, out.1 == word.len() % 16,
))]
fn location(word: &[u8]) -> (usize, u16) {
    let first = if word.is_empty() { 0 } else { word[0] };
    (first as usize, (word.len() % 16) as u16)
}

#[cfg_attr(verus_only, verus_verify)]
impl TermMask {
    /// Creates a mask that rejects every word.
    ///
    /// ```
    /// use repo_reaper_search_kernel::TermMask;
    ///
    /// let mask = TermMask::empty();
    /// assert!(!mask.may_contain(b"parse"));
    /// assert!(!mask.may_contain(b""));
    /// ```
    #[cfg_attr(verus_only, verus_spec(out =>
        ensures forall|i: int, n: u16| 0 <= i < 256 && n < 16 ==> !#[trigger] out.bit(i,n),
    ))]
    pub fn empty() -> Self {
        let out = Self { rows: [0; 256] };
        proof! {
            assert forall|i:int,n:u16| 0 <= i < 256 && n < 16 implies !#[trigger] out.bit(i,n) by {
                assert(out.rows@[i] == 0);
                assert(0u16 & (1u16 << n) == 0) by(bit_vector);
            }
        }
        out
    }

    /// Adds a word. Words cannot be removed.
    ///
    /// ```
    /// use repo_reaper_search_kernel::TermMask;
    ///
    /// let mut mask = TermMask::empty();
    /// mask.insert(b"parse");
    /// assert!(mask.may_contain(b"parse"));
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(
        ensures
            final(self).permits(word@),
            forall|i:int, n:u16| 0 <= i < 256 && n < 16 ==>
                #[trigger] final(self).bit(i,n) ==
                    (old(self).bit(i,n) || (i == row(word@) && n == word.len() % 16)),
    ))]
    pub fn insert(&mut self, word: &[u8]) {
        let (i, n) = location(word);
        self.rows[i] = record_bit(self.rows[i], n);
    }

    /// Returns whether `word` may have been inserted. `false` is definite.
    ///
    /// ```
    /// use repo_reaper_search_kernel::TermMask;
    ///
    /// let mut mask = TermMask::empty();
    /// mask.insert(b"parse");
    /// assert!(!mask.may_contain(b"parser"));
    /// // The same first byte and length share a bit, so confirm hits exactly.
    /// assert!(mask.may_contain(b"print"));
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(out => ensures out == self.permits(word@),))]
    pub fn may_contain(&self, word: &[u8]) -> bool {
        let (i, n) = location(word);
        self.rows[i] & (1u16 << n) != 0
    }
}

#[cfg(not(verus_only))]
impl<'a> FromIterator<&'a str> for TermMask {
    fn from_iter<T: IntoIterator<Item = &'a str>>(words: T) -> Self {
        let mut mask = Self::empty();
        for word in words {
            mask.insert(word.as_bytes());
        }
        mask
    }
}

#[cfg(test)]
mod tests {
    use super::TermMask;

    quickcheck::quickcheck! {
        fn permits_every_inserted_term(words: Vec<String>, query: String) -> bool {
            let mask: TermMask = words.iter().map(String::as_str).collect();
            let same_bit = |word: &String| {
                word.as_bytes().first().copied().unwrap_or_default() ==
                    query.as_bytes().first().copied().unwrap_or_default()
                    && word.len() % 16 == query.len() % 16
            };
            words.iter().all(|word| mask.may_contain(word.as_bytes()))
                && mask.may_contain(query.as_bytes()) == words.iter().any(same_bit)
        }
    }
}
