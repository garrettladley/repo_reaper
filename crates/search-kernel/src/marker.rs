//! Case-insensitive ASCII phrases at the start of a header.

#[cfg(verus_only)]
use vstd::prelude::*;

#[cfg(verus_only)]
verus! {
    pub open spec fn lower(c: u8) -> int {
        if 65 <= c <= 90 { c + 32 } else { c as int }
    }

    pub open spec fn continuation(c: u8) -> bool {
        65 <= c <= 90 || 97 <= c <= 122 || 48 <= c <= 57 || c == 95 || c >= 128
    }

    pub open spec fn phrase(s: Seq<u8>, key: Seq<u8>) -> bool {
        &&& 0 < key.len() <= s.len()
        &&& forall|i: int| 0 <= i < key.len() ==> lower(#[trigger] s[i]) == key[i]
        &&& key.len() < s.len() ==> !continuation(s[key.len() as int])
    }
}

/// Match a nonempty lowercase ASCII phrase. An identifier suffix or a
/// non-ASCII byte immediately after the phrase cannot end the final word.
#[inline]
#[cfg_attr(verus_only, verus_spec(found => ensures found == phrase(s@, key@),))]
pub fn header_marker(s: &[u8], key: &[u8]) -> bool {
    if key.is_empty() || key.len() > s.len() {
        return false;
    }
    let mut i = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            i <= key.len() <= s.len(), 0 < key.len(),
            forall|j: int| 0 <= j < i ==> lower(#[trigger] s@[j]) == key@[j],
        decreases key.len() - i,
    ))]
    while i < key.len() {
        let c = s[i];
        let folded = match c {
            b'A'..=b'Z' => c + 32,
            _ => c,
        };
        if folded != key[i] {
            proof! { assert(lower(s@[i as int]) != key@[i as int]); }
            return false;
        }
        i += 1;
    }
    if i == s.len() {
        return true;
    }
    !matches!(s[i], b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | 128..=255)
}

#[cfg(test)]
mod tests {
    use super::header_marker;

    quickcheck::quickcheck! {
        fn agrees_with_ascii_lowercase(raw: Vec<u8>, length: u8, flip: bool) -> bool {
            let end = usize::from(length) % (raw.len()+1);
            let mut key = raw[..end].to_ascii_lowercase();
            if flip && !key.is_empty() { key[end - 1] ^= 1; }
            let expected = !key.is_empty()
                && raw.to_ascii_lowercase().starts_with(&key)
                && raw.get(end).is_none_or(|c| c.is_ascii() && !c.is_ascii_alphanumeric() && *c != b'_');
            header_marker(&raw, &key) == expected
        }
    }
}
