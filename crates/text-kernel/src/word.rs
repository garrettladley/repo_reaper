//! Necessary byte conditions for a two-character ASCII word.

#[cfg(verus_only)]
use vstd::prelude::*;

#[cfg(verus_only)]
verus! {
    pub open spec fn word(c: u8) -> bool {
        48 <= c <= 57 || 65 <= c <= 90 || 97 <= c <= 122 || c == 95
    }

    proof fn classified(raw: u64, high: u64, i: u32)
        requires i < 8,
            high == {
                let x = raw & 0x7f7f7f7f7f7f7f7fu64;
                let y = x | 0x2020202020202020u64;
                let letters = ((y + 0x1f1f1f1f1f1f1f1fu64) as u64)
                    & !((y + 0x0505050505050505u64) as u64);
                let digits = ((x + 0x5050505050505050u64) as u64)
                    & !((x + 0x4646464646464646u64) as u64);
                let under = !(((x ^ 0x5f5f5f5f5f5f5f5fu64) + 0x7f7f7f7f7f7f7f7fu64) as u64);
                (letters | digits | under) & 0x8080808080808080u64 & !raw
            },
        ensures
            ((high >> (i*8+7) as u32) & 1 != 0) == word((raw >> (i*8) as u32) as u8),
            high & 0x7f7f7f7f7f7f7f7fu64 == 0,
    {
        let c = (raw >> (i*8) as u32) as u8;
        let x = raw & 0x7f7f7f7f7f7f7f7fu64;
        let y = x | 0x2020202020202020u64;
        assert(((high >> (i*8+7) as u32) & 1 != 0) ==
            ((48 <= c && c <= 57) || (65 <= c && c <= 90) ||
                (97 <= c && c <= 122) || c == 95)
            && high & 0x7f7f7f7f7f7f7f7fu64 == 0) by(bit_vector)
            requires i < 8, c == (raw >> (i*8) as u32) as u8,
                x == raw & 0x7f7f7f7f7f7f7f7fu64,
                y == x | 0x2020202020202020u64,
                high == (((((y + 0x1f1f1f1f1f1f1f1fu64) as u64)
                    & !((y + 0x0505050505050505u64) as u64))
                    | (((x + 0x5050505050505050u64) as u64)
                    & !((x + 0x4646464646464646u64) as u64))
                    | !(((x ^ 0x5f5f5f5f5f5f5f5fu64) + 0x7f7f7f7f7f7f7f7fu64) as u64))
                    & 0x8080808080808080u64 & !raw);
    }

    proof fn packed(high: u64, result: u8, i: u32)
        requires
            i < 8, high & 0x7f7f7f7f7f7f7f7fu64 == 0,
            result == (((((high >> 7u32) as u128 * 0x0102040810204080u128) as u128) >> 56u32) & 255u128) as u8,
        ensures ((result >> i) & 1 != 0) == ((high >> (i*8+7) as u32) & 1 != 0),
    {
        assert(((result >> i) & 1 != 0) == ((high >> (i*8+7) as u32) & 1 != 0)) by(bit_vector)
            requires i < 8, high & 0x7f7f7f7f7f7f7f7fu64 == 0,
                result == (((((high >> 7u32) as u128 * 0x0102040810204080u128) as u128) >> 56u32) & 255u128) as u8;
    }
}

/// Return a mask of the bytes of `raw` that are ASCII letters, digits or `_`.
/// Bit `i` describes lane `i`.
///
/// Lane zero is the low byte, so load text with [`u64::from_le_bytes`] to make
/// bit `i` describe byte `i`. Non-ASCII bytes are never word bytes.
///
/// Clears each high bit before doing additions so that no byte carries into its
/// neighbor, then excludes non-ASCII lanes.
///
/// ```
/// use repo_reaper_text_kernel::word_lanes;
///
/// let raw = u64::from_le_bytes(*b"fn go_1(");
/// assert_eq!(word_lanes(raw), 0b0111_1011);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures forall|i: u32| i < 8 ==> ((out >> i) & 1 != 0) ==
        word(#[trigger] ((raw >> (i*8) as u32) as u8)),
))]
pub fn word_lanes(raw: u64) -> u8 {
    let x = raw & 0x7f7f_7f7f_7f7f_7f7f;
    let y = x | 0x2020_2020_2020_2020;
    proof! {
        assert(x <= 0x7f7f7f7f7f7f7f7fu64 && y <= 0x7f7f7f7f7f7f7f7fu64 &&
            (x ^ 0x5f5f5f5f5f5f5f5fu64) <= 0x7f7f7f7f7f7f7f7fu64) by(bit_vector)
            requires x == raw & 0x7f7f7f7f7f7f7f7fu64, y == x | 0x2020202020202020u64;
    }
    let letters = (y + 0x1f1f_1f1f_1f1f_1f1f) & !(y + 0x0505_0505_0505_0505);
    let digits = (x + 0x5050_5050_5050_5050) & !(x + 0x4646_4646_4646_4646);
    let under = !((x ^ 0x5f5f_5f5f_5f5f_5f5f) + 0x7f7f_7f7f_7f7f_7f7f);
    let high = (letters | digits | under) & 0x8080_8080_8080_8080 & !raw;
    let lanes = (high >> 7) as u128 * 0x0102_0408_1020_4080;
    let out = ((lanes >> 56) & 255) as u8;
    proof! {
        assert forall|i: u32| i < 8 implies ((out >> i) & 1 != 0) ==
            word(#[trigger] ((raw >> (i*8) as u32) as u8)) by {
            classified(raw,high,i);
            packed(high,out,i);
        }
    }
    out
}

/// Find the ends of two-byte words in a chunk of eight bytes. Bit i in
/// the result marks a delimiter preceded by exactly two word bytes.
///
/// The low three bits are the previous chunk's final lanes, oldest lowest, and
/// bits 3 through 10 are this chunk's [`word_lanes`]. Use zero for the previous
/// lanes at the start of the input. A word that touches the end of the input is
/// found only if a delimiter lane follows it.
///
/// ```
/// use repo_reaper_text_kernel::{word_ends, word_lanes};
///
/// let lanes = |chunk: &[u8; 8]| u16::from(word_lanes(u64::from_le_bytes(*chunk)));
///
/// // "if" straddles the two chunks, so its end shows up in the second.
/// let first = lanes(b"return i") << 3;
/// assert_eq!(word_ends(first), 0);
/// let second = (first >> 8) | (lanes(b"f x = 1;") << 3);
/// assert_eq!(word_ends(second), 0b0000_0010);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures forall|i: u16| i < 8 ==> (#[trigger] ((out as u16) >> i) & 1 != 0) ==
        (((bits >> i) & 15) == 6),
))]
pub fn word_ends(bits: u16) -> u8 {
    let out = (!(bits | (bits >> 3)) & (bits >> 1) & (bits >> 2)) as u8;
    proof! {
        assert(out == (!(bits | (bits >> 3u32)) & (bits >> 1u32) & (bits >> 2u32)) as u8);
        assert forall|i: u16| i < 8 implies (#[trigger] ((out as u16) >> i) & 1 != 0)
            == (((bits >> i) & 15) == 6) by {
            assert((((out as u16) >> i) & 1 != 0) == (((bits >> i) & 15) == 6)) by(bit_vector)
                requires i < 8, out == (!(bits | (bits >> 3u32)) & (bits >> 1u32) & (bits >> 2u32)) as u8;
        }
    }
    out
}
