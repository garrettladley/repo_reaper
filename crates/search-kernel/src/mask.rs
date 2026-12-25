//! Candidate filters must not drop a possible starting position.

#[cfg(verus_only)]
use vstd::prelude::*;

#[cfg(verus_only)]
verus! {
    pub open spec fn set(mask: u16, bucket: u16) -> bool {
        mask & (1u16 << bucket) != 0
    }

    proof fn establish_bit(mask:u16, bucket:u16,i:u16)
        requires bucket < 16, i < 16,
        ensures set(mask | (1u16 << bucket),i) == (set(mask,i) || i == bucket),
    {
        assert(((mask | (1u16 << bucket)) & (1u16 << i) != 0)
            == ((mask & (1u16 << i) != 0) || i == bucket)) by(bit_vector)
            requires bucket < 16, i < 16;
    }

    proof fn shifted(mask:u16, positions:u16, offset:u16, i:u16)
        requires offset < 16, i < 16,
        ensures set(mask & ((((positions as u32) | ((positions as u32) << 16u32)) >> offset) as u16),i)
               == (set(mask,i) && set(positions,((i+offset)%16) as u16)),
    {
        assert(((mask & ((((positions as u32) | ((positions as u32) << 16u32)) >> offset) as u16)) & (1u16 << i) != 0)
            == ((mask & (1u16 << i) != 0) && (positions & (1u16 << ((i+offset)%16) as u16) != 0))) by(bit_vector)
            requires offset < 16, i < 16;
    }
}

/// Returns `mask` with bit `bucket` set, counting from the low bit.
///
/// `bucket` must be below 16. Larger values panic when overflow checks are on and
/// otherwise set the wrong bit.
///
/// ```
/// use repo_reaper_search_kernel::record_bit;
///
/// assert_eq!(record_bit(0b0001, 3), 0b1001);
/// assert_eq!(record_bit(0b1001, 3), 0b1001);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    requires bucket < 16,
    ensures forall|i: u16| i < 16 ==> #[trigger] set(out,i) == (set(mask,i) || i == bucket),
))]
pub fn record_bit(mask: u16, bucket: u16) -> u16 {
    proof! {
        assert forall|i:u16| i < 16 implies #[trigger] set(mask | (1u16 << bucket),i) == (set(mask,i) || i == bucket) by {
            establish_bit(mask,bucket,i);
        }
    }
    mask | (1u16 << bucket)
}

/// Keeps the candidate starts in `mask` that have a matching position `offset` later.
///
/// Both masks record positions modulo 16. Bit `i` survives if bit `(i + offset) % 16` of
/// `positions` is set. True starts are never dropped, but positions that differ by a
/// multiple of 16 look the same, so survivors still need an exact check. `offset` must be
/// below 16.
///
/// ```
/// use repo_reaper_search_kernel::align_starts;
///
/// let starts = 1 << 2 | 1 << 15;
/// let positions = 1 << 0 | 1 << 7;
/// // Start 15 continues at position 16, stored as bit 0. Start 2 would need position 3.
/// assert_eq!(align_starts(starts, positions, 1), 1 << 15);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    requires offset < 16,
    ensures forall|i: u16| i < 16 ==> #[trigger] set(out,i) ==
            (set(mask,i) && set(positions,((i+offset)%16) as u16)),
))]
pub fn align_starts(mask: u16, positions: u16, offset: u16) -> u16 {
    let doubled = (positions as u32) | ((positions as u32) << 16);
    let out = mask & ((doubled >> offset) as u16);
    proof! {
        assert forall|i:u16| i < 16 implies #[trigger] set(out,i) ==
            (set(mask,i) && set(positions,((i+offset)%16) as u16)) by {
            shifted(mask,positions,offset,i);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{align_starts, record_bit};

    #[test]
    fn all_position_masks_match_rotated_intersection() {
        for positions in 0..=u16::MAX {
            for offset in 0..16 {
                let allowed = record_bit(0x5454, offset);
                assert_eq!(
                    align_starts(allowed, positions, offset),
                    allowed & positions.rotate_right(offset.into())
                );
            }
        }
    }
}
