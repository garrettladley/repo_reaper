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

    pub open spec fn key_at(bytes:Seq<u8>,i:int) -> u16 {
        gram(bytes[i],bytes[i+1],bytes[i+2])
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

/// Fold a precomputed key into any nonempty slice. Power-of-two lengths
/// give the best distribution, but are unnecessary for correctness.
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

/// The same three UTF-8 bytes always request the same bit in a document.
#[inline]
#[cfg_attr(verus_only, verus_spec(out => ensures out == gram(a,b,c),))]
pub fn triple_key(a: u8, b: u8, c: u8) -> u16 {
    let pack = a as u32 | ((b as u32) << 8) | ((c as u32) << 16);
    (pack.wrapping_mul(0x9e37_79b1) >> 16) as u16
}

#[cfg_attr(verus_only, verus_spec(
    ensures
        final(words).len() == old(words).len(),
        forall|i: int| 0 <= i && i + 2 < bytes.len() ==>
            possible(final(words)@, #[trigger] key_at(bytes@,i)),
        forall|q:u16| possible(old(words)@,q) ==> #[trigger] possible(final(words)@,q),
))]
pub fn record_triples(words: &mut [u16], bytes: &[u8]) {
    if bytes.len() < 3 {
        return;
    }
    let mut i = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            bytes.len() >= 3,
            i <= bytes.len() - 2,
            words.len() == old(words).len(),
            forall|j:int| 0 <= j < i ==> possible(words@,#[trigger] key_at(bytes@,j)),
            forall|q:u16| possible(old(words)@,q) ==> #[trigger] possible(words@,q),
        decreases bytes.len() - i,
    ))]
    while i < bytes.len() - 2 {
        let key = triple_key(bytes[i], bytes[i + 1], bytes[i + 2]);
        mark_key(words, key);
        proof! {
            assert(key == key_at(bytes@, i as int));
            assert forall|j:int| 0 <= j <= i implies possible(words@,#[trigger] key_at(bytes@,j)) by {
                if j == i {
                    assert(key == key_at(bytes@,j));
                }
            }
        }
        i += 1;
    }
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
