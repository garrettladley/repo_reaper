//! Little-endian base-128 words in frequency-only posting lists.

#[cfg(verus_only)]
use vstd::prelude::*;

/// Outcome of reading one variable-length integer with [`read_vbyte`].
///
/// ```
/// use repo_reaper_position_kernel::{Word, read_vbyte};
///
/// let describe = |bytes: &[u8]| match read_vbyte(bytes, 0).1 {
///     Word::Value(value) => format!("read {value}"),
///     Word::Truncated => "need more bytes".to_owned(),
///     Word::Overflow => "corrupt".to_owned(),
/// };
/// assert_eq!(describe(&[0xac, 0x02]), "read 300");
/// assert_eq!(describe(&[0xac]), "need more bytes");
/// assert_eq!(describe(&[0xff; 5]), "corrupt");
/// ```
#[cfg_attr(not(verus_only), derive(Debug, Copy, Clone, PartialEq, Eq))]
pub enum Word {
    /// A complete integer.
    Value(u32),
    /// The input ended before the integer did.
    Truncated,
    /// The integer does not fit in a `u32`.
    Overflow,
}

/// Only four payload bits remain after four base-128 digits.
pub const LAST: u32 = 268_435_456;

/// Returns the `(start, end)` byte range of a posting list, with `end` exclusive.
///
/// Returns `None` if the range runs past `size`, the byte length of the postings. Offsets that
/// would overflow are rejected too.
/// The dictionary stores byte counts as u64, including on 32-bit hosts.
///
/// ```
/// use repo_reaper_position_kernel::posting_range;
///
/// assert_eq!(posting_range(4, 6, 10), Some((4, 10)));
/// assert_eq!(posting_range(4, 7, 10), None);
/// assert_eq!(posting_range(4, u64::MAX, 10), None);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out.is_some() <==> offset + count <= size,
        out matches Some(r) ==> r.0 == offset && r.1 == offset + count && r.0 <= r.1 <= size,
))]
pub fn posting_range(offset: u64, count: u64, size: usize) -> Option<(usize, usize)> {
    if offset > size as u64 || count > size as u64 - offset {
        return None;
    }
    Some((offset as usize, (offset + count) as usize))
}

#[cfg(verus_only)]
verus! {
    pub open spec fn place(p: int) -> bool {
        p == 1 || p == 128 || p == 16384 || p == 2097152 || p == LAST
    }

    pub open spec fn read_word(bytes: Seq<u8>, i: int, p: int, value: int) -> (int, Word)
        decreases bytes.len() - i,
    {
        if i < 0 || i >= bytes.len() { (i, Word::Truncated) }
        else if !place(p) || value < 0 || value >= p || (p == LAST && bytes[i] >= 16) {
            (i + 1, Word::Overflow)
        } else if bytes[i] < 128 {
            let n = value + bytes[i] * p;
            if n <= u32::MAX { (i + 1, Word::Value(n as u32)) }
            else { (i + 1, Word::Overflow) }
        } else {
            read_word(bytes, i + 1, p * 128, value + (bytes[i] - 128) * p)
        }
    }
}

/// Reads three one-byte integers starting at offset `i`, the common case for a posting header.
///
/// Returns `None` if fewer than three bytes remain or any of them starts a longer integer. Fall
/// back to [`read_vbyte`] then.
/// Three one-byte integers are a complete posting header. The payload
/// (if any) follows immediately after these digits.
///
/// ```
/// use repo_reaper_position_kernel::short_posting;
///
/// let bytes = [9, 5, 2, 1, 0x80];
/// assert_eq!(short_posting(&bytes, 1), Some((5, 2, 1)));
/// assert_eq!(short_posting(&bytes, 2), None);
/// assert_eq!(short_posting(&bytes, 3), None);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out.is_some() <==> (i + 3 <= bytes.len() && bytes@[i as int] < 128 &&
            bytes@[i + 1] < 128 && bytes@[i + 2] < 128),
        out matches Some(h) ==> (
            read_word(bytes@,i as int,1,0) == (i + 1,Word::Value(h.0)) &&
            read_word(bytes@,i + 1,1,0) == (i + 2,Word::Value(h.1)) &&
            read_word(bytes@,i + 2,1,0) == (i + 3,Word::Value(h.2))
        ),
))]
pub fn short_posting(bytes: &[u8], i: usize) -> Option<(u32, u32, u32)> {
    if i > bytes.len() || bytes.len() - i < 3 {
        return None;
    }
    let (a, b, c) = (bytes[i], bytes[i + 1], bytes[i + 2]);
    proof! { assert((a | b | c) >= 128 <==> a >= 128 || b >= 128 || c >= 128) by(bit_vector); }
    if (a | b | c) >= 128 {
        None
    } else {
        Some((u32::from(a), u32::from(b), u32::from(c)))
    }
}

/// Emits one low digit and returns the remaining high digits.
///
/// The byte holds the low seven bits of `value`, with its top bit set if more bytes follow.
/// Encoding is finished when the remainder is zero. [`read_vbyte`] decodes the bytes.
///
/// ```
/// use repo_reaper_position_kernel::vbyte_head;
///
/// let (mut value, mut bytes) = (300, Vec::new());
/// loop {
///     let (byte, rest) = vbyte_head(value);
///     bytes.push(byte);
///     value = rest;
///     if rest == 0 {
///         break;
///     }
/// }
/// assert_eq!(bytes, [0xac, 0x02]);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out.0 >= 128 <==> out.1 > 0,
        value == out.0 % 128 + 128 * out.1,
        value > 0 ==> out.1 < value,
))]
pub fn vbyte_head(value: u32) -> (u8, u32) {
    if value < 128 {
        (value as u8, 0)
    } else {
        ((128 + value % 128) as u8, value / 128)
    }
}

/// Reads one integer at offset `start`, returning the offset after it and the outcome.
///
/// Return the next offset, including consumed bytes on failure. Never
/// shift away high payload bits or consume a sixth byte on overflow.
///
/// A `start` at or past the end is [`Word::Truncated`] and consumes nothing. Overlong encodings
/// such as `[0x80, 0x00]` for zero are accepted.
///
/// ```
/// use repo_reaper_position_kernel::{Word, read_vbyte};
///
/// let bytes = [0xac, 0x02, 7];
/// assert_eq!(read_vbyte(&bytes, 0), (2, Word::Value(300)));
/// assert_eq!(read_vbyte(&bytes, 2), (3, Word::Value(7)));
/// assert_eq!(read_vbyte(&bytes, 3), (3, Word::Truncated));
///
/// // The fifth byte may only hold the top four bits of a `u32`.
/// assert_eq!(read_vbyte(&[0xff; 6], 0), (5, Word::Overflow));
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        (out.0 as int, out.1) == read_word(bytes@, start as int, 1, 0),
        start <= out.0 <= start + 5,
        start <= bytes.len() ==> out.0 <= bytes.len(),
))]
pub fn read_vbyte(bytes: &[u8], start: usize) -> (usize, Word) {
    if start < bytes.len() && bytes[start] < 128 {
        return (start + 1, Word::Value(u32::from(bytes[start])));
    }
    read_long_word(bytes, start)
}

#[inline(never)]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        (out.0 as int, out.1) == read_word(bytes@, start as int, 1, 0),
        start <= out.0 <= start + 5,
        start <= bytes.len() ==> out.0 <= bytes.len(),
))]
fn read_long_word(bytes: &[u8], start: usize) -> (usize, Word) {
    let mut i = start;
    let mut value = 0u32;
    let mut p = 1u32;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            place(p as int), value < p,
            start <= i <= start + 4,
            (i == start || i <= bytes.len()),
            i == start + 4 ==> p == LAST,
            i == start + 3 ==> p == 2097152,
            i == start + 2 ==> p == 16384,
            i == start + 1 ==> p == 128,
            i == start ==> p == 1,
            read_word(bytes@, start as int, 1, 0) == read_word(bytes@, i as int, p as int, value as int),
        decreases LAST - p,
    ))]
    loop {
        proof! { reveal_with_fuel(read_word, 2); }
        if i >= bytes.len() {
            return (i, Word::Truncated);
        }
        let byte = bytes[i];
        i += 1;
        if p == LAST && byte >= 16 {
            return (i, Word::Overflow);
        }
        proof! {
            if p == LAST {
                assert(byte < 16);
                assert(value + byte * p <= u32::MAX) by(nonlinear_arith)
                    requires p == 268435456, value < p, byte < 16;
            } else {
                assert(0 < p <= 2097152);
                assert(value + byte * p <= u32::MAX) by(nonlinear_arith)
                    requires value < p, p <= 2097152, byte <= 255;
            }
        }
        if byte < 128 {
            return (i, Word::Value(value + u32::from(byte) * p));
        }
        value += u32::from(byte - 128) * p;
        p *= 128;
    }
}
