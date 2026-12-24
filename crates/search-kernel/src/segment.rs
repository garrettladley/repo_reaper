//! Find ASCII camel-case, acronym, digit and separator boundaries in source.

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

    pub open spec fn mixed(classes: u8) -> bool {
        ||| classes & 8 != 0
        ||| classes & 1 != 0 && classes & 2 != 0
        ||| classes & 4 != 0 && (classes & 1 != 0 || classes & 2 != 0)
    }

    spec fn covers(classes: u8, c: u8) -> bool {
        &&& lower(c) ==> classes & 1 != 0
        &&& upper(c) ==> classes & 2 != 0
        &&& digit(c) ==> classes & 4 != 0
        &&& c == 45 || c == 95 ==> classes & 8 != 0
    }

    proof fn homogeneous_word(s: Seq<u8>, classes: u8, i: int)
        requires
            0 < i < s.len(), !mixed(classes),
            forall|j: int| 0 <= j < s.len() ==> covers(classes, #[trigger] s[j]),
        ensures !boundary(s, i),
    {
        assert(covers(classes, s[i - 1]));
        assert(covers(classes, s[i]));
        if i + 1 < s.len() { assert(covers(classes, s[i + 1])); }
    }
}

/// Bits 0 through 3 mean ASCII lowercase, uppercase, digit and separator.
/// Higher bits are reserved for normalization and cannot introduce a split.
#[inline]
#[cfg_attr(verus_only, verus_spec(result =>
    ensures result == mixed(classes),
))]
pub fn may_split(classes: u8) -> bool {
    let flags = classes & 15;
    proof! {
        assert((flags != 0 && flags != 1 && flags != 2 && flags != 4) ==
            (classes & 8 != 0 || (classes & 1 != 0 && classes & 2 != 0) ||
             (classes & 4 != 0 && (classes & 1 != 0 || classes & 2 != 0)))) by(bit_vector)
             requires flags == classes & 15;
    }
    !matches!(flags, 0 | 1 | 2 | 4)
}

/// First component end strictly after `start`, or the byte length if exhausted.
/// Interior boundaries always precede ASCII, hence never split a UTF-8 sequence.
#[inline]
#[cfg_attr(verus_only, verus_spec(end =>
    requires start <= bytes.len(),
    ensures
        start <= end <= bytes.len(),
        start < bytes.len() ==> start < end,
        end < bytes.len() ==> boundary(bytes@, end as int),
        end < bytes.len() ==> bytes@[end as int] < 128,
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
