//! Compact per-document membership. Empty storage means "unknown".

#[cfg(verus_only)]
use vstd::prelude::*;

use crate::record_bit;

#[cfg(verus_only)]
verus! {
    pub open spec fn gram(a:u8,b:u8,c:u8) -> u16 {
        let pack = (a as u32) | ((b as u32) << 8u32) | ((c as u32) << 16u32);
        ((((pack as int * 2654435761) % 4294967296) as u32) >> 16u32) as u16
    }

    // Opaque so loop proofs track window keys by position, without unfolding the nonlinear hash.
    #[verifier::opaque]
    pub open spec fn key_at(bytes:Seq<u8>,i:int) -> u16 {
        gram(bytes[i],bytes[i+1],bytes[i+2])
    }

    pub open spec fn join(left:u16, right:u16) -> u16 {
        ((((left as u32) << 5u32) | ((left as u32) >> 11u32)) as u16) ^ right
    }

    pub open spec fn six_at(bytes: Seq<u8>,i:int) -> u16 {
        join(key_at(bytes,i),key_at(bytes,i+3))
    }

    spec fn row(n: int, key: u16) -> int {
        (((key >> 4u16) as usize) & ((n-1) as usize)) as int
    }

    pub closed spec fn possible(words: Seq<u16>, key: u16) -> bool {
        words.len() == 0 ||
        crate::mask::set(words[row(words.len() as int,key)], key & 15u16)
    }

    proof fn bounds(len: usize, key: u16)
        requires len > 0,
        ensures 0 <= row(len as int,key) < len, key & 15u16 < 16,
    {
        assert(((key >> 4u16) as usize & ((len-1) as usize)) < len) by(bit_vector)
            requires len > 0;
        assert(key & 15u16 < 16) by(bit_vector);
    }
}

/// Adds a precomputed key to a document's signature.
///
/// The key folds into any nonempty slice and sets one bit. Power-of-two lengths give the
/// best distribution, but are unnecessary for correctness. An empty slice stays empty.
///
/// ```
/// use repo_reaper_search_kernel::{mark_key, may_have_key};
///
/// let mut words = [0; 64];
/// mark_key(&mut words, 0x1234);
/// assert!(may_have_key(&words, 0x1234));
/// assert_eq!(words.iter().map(|word| word.count_ones()).sum::<u32>(), 1);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(
    ensures
        final(words).len() == old(words).len(),
        possible(final(words)@, key),
        forall|q:u16| possible(old(words)@,q) ==> #[trigger] possible(final(words)@,q),
))]
pub fn mark_key(words: &mut [u16], key: u16) {
    if words.is_empty() {
        return;
    }
    proof! { bounds(words.len(), key); }
    let at = (key >> 4) as usize & (words.len() - 1);
    let prior = words[at];
    words[at] = record_bit(prior, key & 15);
    proof! {
        assert forall|q:u16| possible(old(words)@, q) implies possible(words@,q) by {
            bounds(words.len(),q);
            if row(words.len() as int,q) == at {
                assert(crate::mask::set(prior, q & 15u16));
            }
        }
    }
}

/// Returns whether `key` may have been added to the signature.
///
/// `false` is definite. `true` can be a collision with another key, and is always the
/// answer for an empty slice, which means "unknown". A slice of 4096 words gives every
/// key its own bit.
///
/// ```
/// use repo_reaper_search_kernel::{mark_key, may_have_key};
///
/// let mut words = [0; 64];
/// assert!(!may_have_key(&words, 7));
/// mark_key(&mut words, 7);
/// assert!(may_have_key(&words, 7));
/// // With 64 words, keys that agree in their low ten bits share a bit.
/// assert!(may_have_key(&words, 7 + 1024));
///
/// assert!(may_have_key(&[], 7));
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out => ensures out == possible(words@,key),))]
pub fn may_have_key(words: &[u16], key: u16) -> bool {
    if words.is_empty() {
        return true;
    }
    proof! { bounds(words.len(), key); }
    let at = (key >> 4) as usize & (words.len() - 1);
    words[at] & (1u16 << (key & 15)) != 0
}

/// Hashes three consecutive bytes to a signature key.
///
/// The same three UTF-8 bytes always request the same bit in a document. Different
/// triples can share a key.
///
/// ```
/// use repo_reaper_search_kernel::{may_have_key, record_windows, triple_key};
///
/// let mut words = [0; 4096];
/// record_windows(&mut words, b"fn main");
/// assert!(may_have_key(&words, triple_key(b'm', b'a', b'i')));
/// assert!(!may_have_key(&words, triple_key(b'i', b'a', b'm')));
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out => ensures out == gram(a,b,c),))]
pub fn triple_key(a: u8, b: u8, c: u8) -> u16 {
    let pack = a as u32 | ((b as u32) << 8) | ((c as u32) << 16);
    (pack.wrapping_mul(0x9e37_79b1) >> 16) as u16
}

/// Combines the keys of two adjacent triples into one key for all six bytes.
///
/// This gives a longer literal one additional membership test. The order of the
/// arguments matters: `left` covers the first three bytes.
///
/// ```
/// use repo_reaper_search_kernel::six_key;
///
/// // `left` rotates by five bits before the exclusive or.
/// assert_eq!(six_key(1, 2), 32 ^ 2);
/// assert_eq!(six_key(2, 1), 64 ^ 1);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out => ensures out == join(left,right),))]
pub fn six_key(left: u16, right: u16) -> u16 {
    let wide = left as u32;
    (((wide << 5) | (wide >> 11)) as u16) ^ right
}

/// Adds every three- and six-byte window of `bytes` to a document's signature.
///
/// One pass keeps the previous three keys in registers to avoid a second hash or a second
/// scan. Existing keys are kept. Inputs shorter than three bytes add nothing, so do not
/// use the signature to reject shorter literals.
///
/// ```
/// use repo_reaper_search_kernel::{may_have_key, record_windows, six_key, triple_key};
///
/// let mut words = [0; 4096];
/// record_windows(&mut words, b"fn search()");
///
/// let [sea, rch] = [b"sea", b"rch"].map(|&[a, b, c]| triple_key(a, b, c));
/// assert!(may_have_key(&words, sea) && may_have_key(&words, rch));
/// assert!(may_have_key(&words, six_key(sea, rch)));
/// // Both triples occur, but never as "rchsea".
/// assert!(!may_have_key(&words, six_key(rch, sea)));
/// ```
#[cfg_attr(verus_only, verus_spec(
    ensures
        final(words).len() == old(words).len(),
        forall|i: int| 0 <= i && i + 2 < bytes.len() ==>
            possible(final(words)@, #[trigger] key_at(bytes@,i)),
        forall|i: int| 0 <= i && i + 5 < bytes.len() ==>
            possible(final(words)@, #[trigger] six_at(bytes@,i)),
        forall|q:u16| possible(old(words)@,q) ==> #[trigger] possible(final(words)@,q),
))]
pub fn record_windows(words: &mut [u16], bytes: &[u8]) {
    if bytes.len() < 3 {
        return;
    }
    let (mut oldest, mut middle, mut latest) = (0u16, 0u16, 0u16);
    let mut i = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            bytes.len() >= 3,
            i <= bytes.len() - 2,
            words.len() == old(words).len(),
            i >= 3 ==> oldest == key_at(bytes@,i-3),
            i >= 2 ==> middle == key_at(bytes@,i-2),
            i >= 1 ==> latest == key_at(bytes@,i-1),
            forall|j:int| 0 <= j < i ==> possible(words@,#[trigger] key_at(bytes@,j)),
            forall|j:int| 0 <= j && j+3 < i ==> possible(words@,#[trigger] six_at(bytes@,j)),
            forall|q:u16| possible(old(words)@,q) ==> #[trigger] possible(words@,q),
        decreases bytes.len() - i,
    ))]
    while i < bytes.len() - 2 {
        let key = triple_key(bytes[i], bytes[i + 1], bytes[i + 2]);
        mark_key(words, key);
        proof! {
            assert(key == key_at(bytes@, i as int)) by { reveal(key_at); }
            assert forall|j:int| 0 <= j <= i implies possible(words@,#[trigger] key_at(bytes@,j)) by {
                if j == i {
                    assert(key == key_at(bytes@,j));
                }
            }
        }
        if i >= 3 {
            let joined = six_key(oldest, key);
            mark_key(words, joined);
            proof! {
                assert(joined == six_at(bytes@,i-3));
                assert forall|j:int| 0 <= j && j+3 <= i implies possible(words@,#[trigger] six_at(bytes@,j)) by {
                    if j+3 == i {
                        assert(joined == six_at(bytes@,j));
                    }
                }
            }
        }
        oldest = middle;
        middle = latest;
        latest = key;
        i += 1;
    }
    proof! { assert(i == bytes.len() - 2); }
}

#[cfg(test)]
mod tests {
    use super::*;

    quickcheck::quickcheck! {
        fn collisions_cannot_erase_keys(keys:Vec<u16>,len:u8)->bool {
            let mut rows=vec![0; usize::from(len)];
            for &key in &keys {mark_key(&mut rows,key);}
            keys.iter().all(|key|may_have_key(&rows,*key))
        }
    }

    #[test]
    fn full_table_has_one_bit_per_key() {
        let mut words = vec![0; 4096];
        for key in 0..=u16::MAX {
            assert!(!may_have_key(&words, key));
            mark_key(&mut words, key);
            assert!(may_have_key(&words, key));
        }
        assert!(words.iter().all(|v| *v == u16::MAX));
    }
}
