//! Little-endian base-128 words in frequency-only posting lists.

#[cfg(verus_only)]
use vstd::prelude::*;

#[cfg_attr(not(verus_only), derive(Debug, Copy, Clone, PartialEq, Eq))]
pub enum Word {
    Value(u32),
    Truncated,
    Overflow,
}

/// Only four payload bits remain after four base-128 digits.
pub const LAST: u32 = 268_435_456;

/// The dictionary stores byte counts as u64, including on 32-bit hosts.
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

/// Three one-byte integers are a complete posting header. The payload
/// (if any) follows immediately after these digits.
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

/// Emit one low digit and return the remaining high digits.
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

/// Return the next offset, including consumed bytes on failure. Never
/// shift away high payload bits or consume a sixth byte on overflow.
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
