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

#[cfg(verus_only)]
verus! {
    pub open spec fn quartet(a:u8, b:u8, c:u8, d:u8) -> u8 {
        a | (b << 2u32) | (c << 4u32) | (d << 6u32)
    }
}

/// Extract the two-bit category of `scalar` from `packed`, shifted left by four.
///
/// Four consecutive Unicode scalars share a byte. The one with
/// `scalar % 4 == 0` uses the lowest two bits. The category goes
/// above the four ASCII flags, so it cannot change component boundaries.
///
/// ```
/// use repo_reaper_text_kernel::{may_split, unicode_flags};
///
/// // Categories 0, 1, 2 and 3 for U+00E8 through U+00EB.
/// let packed = 0b11_10_01_00;
/// assert_eq!(unicode_flags(packed, 0xE9), 0b01_0000);
/// assert_eq!(unicode_flags(packed, 0xEB), 0b11_0000);
/// assert!(!may_split(unicode_flags(packed, 0xEB)));
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out & 15 == 0,
        forall|a:u8, b:u8, c:u8, d:u8| a < 4 && b < 4 && c < 4 && d < 4
            && #[trigger] quartet(a,b,c,d) == packed ==>
            out == ((if scalar % 4 == 0 { a } else if scalar % 4 == 1 { b }
                else if scalar % 4 == 2 { c } else { d }) << 4u32),
))]
pub fn unicode_flags(packed: u8, scalar: u32) -> u8 {
    let shift = (scalar & 3) << 1;
    proof! {
        assert(((scalar & 3u32) << 1u32) < 8) by(bit_vector);
    }
    let out = ((packed >> shift) & 3) << 4;
    proof! {
        assert((((packed >> shift) & 3u8) << 4u32) & 15u8 == 0) by(bit_vector);
        assert forall|a:u8, b:u8, c:u8, d:u8| a < 4 && b < 4 && c < 4 && d < 4
            && #[trigger] quartet(a,b,c,d) == packed implies
            out == ((if scalar % 4 == 0 { a } else if scalar % 4 == 1 { b }
                else if scalar % 4 == 2 { c } else { d }) << 4u32) by {
            assert((((packed >> ((scalar & 3u32) << 1u32)) & 3u8) << 4u32)
                == ((if scalar % 4u32 == 0 { a } else if scalar % 4u32 == 1 { b }
                else if scalar % 4u32 == 2 { c } else { d }) << 4u32)) by(bit_vector)
                requires a < 4, b < 4, c < 4, d < 4,
                    packed == a | (b << 2u32) | (c << 4u32) | (d << 6u32);
        }
    }
    out
}

/// Return whether a word with these byte classes can have more than one component.
///
/// Bits 0 through 3 mean ASCII lowercase, uppercase, digit and separator.
/// Higher bits are reserved for normalization and cannot introduce a split.
/// `classes` is the union over the word's bytes. It is order-blind, so `true` is
/// only a hint to look for boundaries, while `false` rules them out.
///
/// ```
/// use repo_reaper_text_kernel::may_split;
///
/// const LOWER: u8 = 1;
/// const UPPER: u8 = 2;
/// const DIGIT: u8 = 4;
/// const SEPARATOR: u8 = 8;
///
/// assert!(!may_split(LOWER)); // parse
/// assert!(!may_split(DIGIT)); // 2024
/// assert!(may_split(LOWER | UPPER)); // parseLine, but also Parse
/// assert!(may_split(LOWER | SEPARATOR)); // parse_line
/// ```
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
///
/// A component ends before `_` or `-`, between an ASCII letter and a digit,
/// where lowercase meets uppercase, and before the last capital of an acronym
/// that runs into a capitalized word. A separator at `start` is included in the
/// component, so skip separators first.
///
/// ```
/// use repo_reaper_text_kernel::component_end;
///
/// let word = b"parseHTTPRequest2";
/// assert_eq!(component_end(word, 0), 5); // parse
/// assert_eq!(component_end(word, 5), 9); // HTTP
/// assert_eq!(component_end(word, 9), 16); // Request
/// assert_eq!(component_end(word, 16), 17); // 2
///
/// assert_eq!(component_end(b"max_len", 0), 3);
/// assert_eq!(component_end(b"max_len", 4), 7);
/// ```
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

#[cfg(verus_only)]
verus! {
    pub type Gaps = (Seq<u8>, Seq<u8>, Seq<u8>, Seq<u8>);

    pub open spec fn separated(a: Seq<u8>, b: Seq<u8>, c: Seq<u8>, gaps: Gaps) -> Seq<u8> {
        gaps.0 + a + gaps.1 + b + gaps.2 + c + gaps.3
    }
}

/// Return whether joining the components of `word` drops any separators, which
/// makes the joined form differ from `word`.
///
/// A short identifier has two or three nonempty components, in order.
/// Pass an empty third slice for a pair. Only removed separators can
/// shorten the concatenation when normalization preserves byte offsets.
/// Only lengths are compared, so the result means nothing if the slices are not
/// the components of `word`.
///
/// ```
/// use repo_reaper_text_kernel::join_shortens;
///
/// assert!(join_shortens(b"max_line_len", b"max", b"line", b"len"));
/// assert!(!join_shortens(b"parseline", b"parse", b"line", b""));
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(different =>
    requires
        a.len() > 0, b.len() > 0,
        exists|g: Gaps| word@ == #[trigger] separated(a@, b@, c@, g),
    ensures
        different == (word@ != a@ + b@ + c@),
        a.len() < (a@ + b@ + c@).len(),
        b.len() < (a@ + b@ + c@).len(),
        c.len() < (a@ + b@ + c@).len(),
        (a@ + b@ + c@).len() <= word.len(),
))]
pub fn join_shortens(word: &[u8], a: &[u8], b: &[u8], c: &[u8]) -> bool {
    proof! {
        let g = choose|g: Gaps| word@ == #[trigger] separated(a@, b@, c@, g);
        if word.len() == a.len() + b.len() + c.len() {
            assert(g.0 =~= Seq::<u8>::empty());
            assert(g.1 =~= Seq::<u8>::empty());
            assert(g.2 =~= Seq::<u8>::empty());
            assert(g.3 =~= Seq::<u8>::empty());
            assert(word@ =~= a@ + b@ + c@);
        }
    }
    word.len() != a.len() + b.len() + c.len()
}
