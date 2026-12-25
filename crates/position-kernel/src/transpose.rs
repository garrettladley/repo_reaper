//! Keep small values in low bytes for variable-length integer codecs.

#[cfg(verus_only)]
use vstd::prelude::*;

#[cfg(verus_only)]
verus! {
    pub open spec fn transpose(w: u32) -> u32 {
        (w & 0xff0000ffu32) | ((w & 0x0000ff00u32) << 8u32) | ((w & 0x00ff0000u32) >> 8u32)
    }
}

/// Swaps the two middle bytes of a word.
///
/// Move the low bytes of two half words together, so two small halves give a small word. The
/// permutation is its own inverse, including for unpaired values and full-width escapes.
///
/// ```
/// use repo_reaper_position_kernel::transpose_pair;
///
/// // The halves 1 and 2 now fit in the low 16 bits.
/// assert_eq!(transpose_pair(0x0002_0001), 0x0000_0201);
/// assert_eq!(transpose_pair(0x0000_0201), 0x0002_0001);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures out == transpose(w), transpose(out) == w,
))]
pub fn transpose_pair(w: u32) -> u32 {
    let out = (w & 0xff00_00ff) | ((w & 0x0000_ff00) << 8) | ((w & 0x00ff_0000) >> 8);
    proof! {
        assert((out & 0xff0000ffu32) | ((out & 0x0000ff00u32) << 8u32) |
            ((out & 0x00ff0000u32) >> 8u32) == w) by(bit_vector)
            requires out == (w & 0xff0000ffu32) | ((w & 0x0000ff00u32) << 8u32) |
                ((w & 0x00ff0000u32) >> 8u32);
    }
    out
}

/// Moves the top four bits of a word to the bottom and shifts the rest up.
///
/// Inline hits place the count above all payload slots in memory. With the count at the bottom,
/// words with small slots become small integers. [`count_last`] reverses this.
///
/// ```
/// use repo_reaper_position_kernel::count_first;
///
/// // A count of 3 above the payload 5.
/// assert_eq!(count_first(0x3000_0000_0000_0005), 0x53);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures out == (w << 4u32) | (w >> 60u32),
        (out >> 4u32) | (out << 60u32) == w,
))]
pub fn count_first(w: u64) -> u64 {
    proof! {
        assert((((w << 4u32) | (w >> 60u32)) >> 4u32) |
            (((w << 4u32) | (w >> 60u32)) << 60u32) == w) by(bit_vector);
    }
    w.rotate_left(4)
}

/// Moves the bottom four bits of a word back to the top, reversing [`count_first`].
///
/// ```
/// use repo_reaper_position_kernel::{count_first, count_last};
///
/// assert_eq!(count_last(0x53), 0x3000_0000_0000_0005);
/// assert_eq!(count_last(count_first(u64::MAX - 1)), u64::MAX - 1);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures out == (w >> 4u32) | (w << 60u32),
))]
pub fn count_last(w: u64) -> u64 {
    w.rotate_right(4)
}

#[cfg(test)]
mod tests {
    use super::*;
    quickcheck::quickcheck! {
        fn word_inverses(w: u32, v:u64) -> bool {
            let [a,b,c,d] = w.to_le_bytes();
            transpose_pair(w).to_le_bytes() == [a,c,b,d] &&
                transpose_pair(transpose_pair(w)) == w &&
                count_last(count_first(v)) == v
        }
    }
}
