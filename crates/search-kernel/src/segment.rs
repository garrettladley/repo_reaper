//! Find the next camel-case, acronym, digit or separator boundary in ASCII code.

#[cfg(verus_only)]
use vstd::prelude::*;

#[cfg(verus_only)]
verus! {
    spec fn lower(c: u8) -> bool { 97 <= c <= 122 }
    spec fn upper(c: u8) -> bool { 65 <= c <= 90 }
    spec fn digit(c: u8) -> bool { 48 <= c <= 57 }
    spec fn letter(c: u8) -> bool { lower(c) || upper(c) }

    pub closed spec fn boundary(s: Seq<u8>, i: int) -> bool {
        let previous = s[i - 1];
        let current = s[i];
        ||| current == 45 || current == 95
        ||| lower(previous) && upper(current)
        ||| letter(previous) && digit(current)
        ||| digit(previous) && letter(current)
        ||| upper(previous) && upper(current) && i + 1 < s.len() && lower(s[i + 1])
    }
}

/// First component end strictly after `start`, or the byte length if exhausted.
/// Callers split away non-ASCII text and advance past punctuation between runs.
#[inline]
#[cfg_attr(verus_only, verus_spec(end =>
    requires start <= bytes.len(),
    ensures
        start <= end <= bytes.len(),
        start < bytes.len() ==> start < end,
        end < bytes.len() ==> boundary(bytes@, end as int),
        forall|i: int| start < i < end ==> !#[trigger] boundary(bytes@, i),
))]
pub fn component_end(bytes: &[u8], start: usize) -> usize {
    if start >= bytes.len() {
        return bytes.len();
    }
    let mut i = start + 1;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            start < i <= bytes.len(),
            forall|j: int| start < j < i ==> !#[trigger] boundary(bytes@, j),
        decreases bytes.len() - i,
    ))]
    while i < bytes.len() {
        let a = bytes[i - 1];
        let b = bytes[i];
        let c = if i + 1 < bytes.len() { bytes[i + 1] } else { 0 };
        let a_lower = a.is_ascii_lowercase();
        let a_upper = a.is_ascii_uppercase();
        let b_upper = b.is_ascii_uppercase();
        if b == b'_'
            || b == b'-'
            || (a_lower && b_upper)
            || ((a_lower || a_upper) && b.is_ascii_digit())
            || (a.is_ascii_digit() && b.is_ascii_alphabetic())
            || (a_upper && b_upper && c.is_ascii_lowercase())
        {
            return i;
        }
        proof! { assert(!boundary(bytes@, i as int)); }
        i += 1;
    }
    i
}
