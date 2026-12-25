//! One occurrence per field. A 64-bit word holds up to three slots, then
//! a four-bit count. The first field is always in the low four bits.

#[cfg(verus_only)]
use vstd::prelude::*;

/// Number of bits given to each position in a word of inline hits: 28, 13 or 8.
///
/// Constructed only by [`hit_width`]. A field extent and its position use
/// the same number of bits.
///
/// ```
/// use repo_reaper_position_kernel::{hit_width, pop_hit, prepend_hit};
///
/// let width = hit_width(1).unwrap();
/// let word = prepend_hit(width, 5, 1_000, 40, 1).unwrap();
/// assert_eq!(pop_hit(word, width), (5, 1_000, 40, 1));
/// ```
#[derive(Copy, Clone)]
pub struct HitWidth(u8);

#[cfg(verus_only)]
verus! {
    impl HitWidth {
        pub closed spec fn bits(self) -> u32 { self.0 as u32 }
    }
}

/// Returns the slot width for a word holding `count` hits, or `None` unless `count` is 1, 2 or 3.
///
/// One hit gets 28 bits per position, two get 13 and three get 8. The slots then always fill
/// the low 60 bits, leaving the top four for the count.
///
/// ```
/// use repo_reaper_position_kernel::{hit_width, prepend_hit};
///
/// let width = hit_width(2).unwrap();
/// assert!(prepend_hit(width, 0, 8_191, 0, 2).is_some());
/// assert_eq!(prepend_hit(width, 0, 8_192, 0, 2), None);
///
/// assert!(hit_width(4).is_none());
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out.is_some() <==> 1 <= count <= 3,
        out matches Some(w) ==> (
            width(w.bits()) && count * (4 + 2 * w.bits()) == 60
        ),
))]
pub fn hit_width(count: u32) -> Option<HitWidth> {
    match count {
        1 => Some(HitWidth(28)),
        2 => Some(HitWidth(13)),
        3 => Some(HitWidth(8)),
        _ => None,
    }
}

#[cfg(verus_only)]
verus! {
    pub open spec fn width(w:u32) -> bool {
        w == 8 || w == 13 || w == 28
    }

    pub open spec fn head(word:u64, w:u32) -> (u32, u32, u32, u64) {
        let mask = ((1u32 << w) - 1) as u32;
        (word as u32 & 15, (word >> 4u32) as u32 & mask,
            (word >> ((4 + w) as u32)) as u32 & mask,
            word >> ((4 + 2 * w) as u32))
    }

    proof fn inverse(field:u32,last:u32,pos:u32,tail:u64,w:u32)
        requires width(w), field < 16, pos <= last, last < (1u32 << w),
            tail <= u64::MAX >> ((4 + 2*w) as u32),
        ensures head(((field as u64) | ((last as u64) << 4u32)
            | ((pos as u64) << ((4+w) as u32)) | (tail << ((4+2*w) as u32))), w)
            == (field,last,pos,tail),
    {
        let step = (4+2*w) as u32;
        let word = (field as u64) | ((last as u64) << 4u32)
            | ((pos as u64) << ((4+w) as u32)) | (tail << step);
        assert((word as u32 & 15) == field &&
            ((word >> 4u32) as u32 & (((1u32 << w) - 1) as u32)) == last &&
            ((word >> ((4 + w) as u32)) as u32 & (((1u32 << w) - 1) as u32)) == pos &&
            (word >> step) == tail) by(bit_vector)
            requires w == 8 || w == 13 || w == 28,
                step == 4 + 2 * w, field < 16, pos <= last, last < (1u32 << w),
                tail <= (u64::MAX >> step),
                word == ((field as u64) | ((last as u64) << 4u32)
                    | ((pos as u64) << ((4+w) as u32)) | (tail << step));
    }
}

/// Prepends a slot of field, last possible position and hit position to the slots in `tail`.
///
/// Start with the hit count as `tail` and prepend that many hits, so the count ends up in the
/// top four bits. The hit prepended last is the first that [`pop_hit`] returns.
///
/// Returning `None` requests the wide, lossless format. It happens if `field >= 16`,
/// `pos > last`, `last` does not fit the width, or `tail` has no room for another slot.
///
/// ```
/// use repo_reaper_position_kernel::{hit_width, pop_hit, prepend_hit};
///
/// let width = hit_width(2).unwrap();
/// let tail = prepend_hit(width, 4, 99, 20, 2).unwrap();
/// let word = prepend_hit(width, 1, 9, 3, tail).unwrap();
/// assert_eq!(word >> 60, 2);
/// assert_eq!(pop_hit(word, width), (1, 9, 3, tail));
///
/// assert_eq!(prepend_hit(width, 1, 9, 10, tail), None);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    requires width(size.bits()),
    ensures
        out.is_some() <==> (field < 16 && pos <= last && last < (1u32 << size.bits())
            && tail <= (u64::MAX >> ((4 + 2 * size.bits()) as u32))),
        out matches Some(word) ==> head(word,size.bits()) == (field,last,pos,tail),
))]
pub fn prepend_hit(size: HitWidth, field: u32, last: u32, pos: u32, tail: u64) -> Option<u64> {
    let w = u32::from(size.0);
    let step = 4 + 2 * w;
    if field >= 16 || pos > last || last >= 1 << w || tail > u64::MAX >> step {
        return None;
    }
    let word =
        u64::from(field) | (u64::from(last) << 4) | (u64::from(pos) << (4 + w)) | (tail << step);
    proof! { inverse(field,last,pos,tail,w); }
    Some(word)
}

/// Returns the field, its last possible position, the hit and the suffix.
///
/// The suffix is the `tail` given to [`prepend_hit`]: the remaining slots, then the count.
/// `size` must be the width the word was built with. A different one gives meaningless values.
///
/// ```
/// use repo_reaper_position_kernel::{hit_width, pop_hit, prepend_hit};
///
/// let width = hit_width(2).unwrap();
/// let tail = prepend_hit(width, 4, 99, 20, 2).unwrap();
/// let word = prepend_hit(width, 1, 9, 3, tail).unwrap();
///
/// let (field, last, position, rest) = pop_hit(word, width);
/// assert_eq!((field, last, position), (1, 9, 3));
/// assert_eq!(pop_hit(rest, width), (4, 99, 20, 2));
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    requires width(size.bits()),
    ensures out == head(word,size.bits()),
))]
pub fn pop_hit(word: u64, size: HitWidth) -> (u32, u32, u32, u64) {
    let w = u32::from(size.0);
    proof! { assert(1u32 << w > 0) by(bit_vector) requires w == 8 || w == 13 || w == 28; }
    let mask = (1u32 << w) - 1;
    (
        word as u32 & 15,
        (word >> 4) as u32 & mask,
        (word >> (4 + w)) as u32 & mask,
        word >> (4 + 2 * w),
    )
}

/// Prepends one of three hits whose positions need up to 13 bits, returning the new `(word, high)`.
///
/// Extend the three 20-bit slots with five high bits per quantity.
/// `word` starts at 3 and `high` at zero. Both grow from the right. Read each hit back with
/// [`pop_hit`] at the three-hit width, then [`extend_hit`].
///
/// Returns `None` if `field >= 16`, `position > last`, `last >= 8192`, or either word is full.
///
/// ```
/// use repo_reaper_position_kernel::{extend_hit, hit_width, pop_hit, prepend_extended};
///
/// let (word, high) = prepend_extended(6, 1_000, 300, 3, 0).unwrap();
/// let (field, last, position, rest) = pop_hit(word, hit_width(3).unwrap());
/// assert_eq!((field, rest), (6, 3));
/// assert_eq!(extend_hit(last, position, high), (1_000, 300, 0));
///
/// assert_eq!(prepend_extended(6, 8_192, 300, 3, 0), None);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(result =>
    ensures
        result.is_some() <==> field < 16 && position <= last && last < 8192
            && word < (1u64 << 44u32) && high < (1u32 << 20u32),
        result matches Some(out) ==> (
            out.0 >> 20u32 == word && out.1 >> 10u32 == high
            && out.0 as u32 & 15 == field
            && (((out.0 >> 4u32) as u32 & 255) | ((out.1 & 31) << 8u32)) == last
            && (((out.0 >> 12u32) as u32 & 255) | (((out.1 >> 5u32) & 31) << 8u32)) == position
            && out.1 < (1u32 << 30u32)
        ),
))]
pub fn prepend_extended(
    field: u32,
    last: u32,
    position: u32,
    word: u64,
    high: u32,
) -> Option<(u64, u32)> {
    if field >= 16 || position > last || last >= 8192 || word >= 1 << 44 || high >= 1 << 20 {
        return None;
    }
    let lo = (word << 20) | u64::from(field | ((last & 255) << 4) | ((position & 255) << 12));
    let hi = (high << 10) | (last >> 8) | ((position >> 8) << 5);
    proof! {
        assert({
            let lo = (word<<20u32) | ((field|((last&255)<<4u32)|((position&255)<<12u32)) as u64);
            let hi = (high<<10u32)|(last>>8u32)|((position>>8u32)<<5u32);
            lo >> 20u32 == word && hi >> 10u32 == high
            && lo as u32 & 15 == field
            && (((lo >> 4u32) as u32 & 255) | ((hi & 31) << 8u32)) == last
            && (((lo >> 12u32) as u32 & 255) | (((hi >> 5u32) & 31) << 8u32)) == position
            && hi < (1u32 << 30u32)})
            by(bit_vector) requires field < 16, position <= last, last < 8192,
                word < (1u64<<44u32), high < (1u32<<20u32);
    }
    Some((lo, hi))
}

/// Restores the upper five bits of `last` and `position`, returning them with the rest of `high`.
///
/// `last` and `position` are the low eight bits from [`pop_hit`]. `high` comes from
/// [`prepend_extended`]; pass the returned remainder in when reading the next hit.
///
/// Ordinary inline rows have no upper bits. For them `high` is zero and the values are unchanged.
///
/// ```
/// use repo_reaper_position_kernel::extend_hit;
///
/// // 1000 = 3 * 256 + 232 and 300 = 1 * 256 + 44.
/// assert_eq!(extend_hit(232, 44, 3 | (1 << 5)), (1_000, 300, 0));
/// assert_eq!(extend_hit(232, 44, 0), (232, 44, 0));
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures out.0 == last | ((high & 31) << 8u32),
            out.1 == position | (((high >> 5u32) & 31) << 8u32),
            out.2 == high >> 10u32,
            high == 0 ==> (out.0 == last && out.1 == position && out.2 == 0),
))]
pub fn extend_hit(last: u32, position: u32, high: u32) -> (u32, u32, u32) {
    let out = (
        last | ((high & 31) << 8),
        position | (((high >> 5) & 31) << 8),
        high >> 10,
    );
    proof! {
        assert(high == 0 ==> ((last | ((high & 31) << 8u32)) == last &&
            (position | (((high >> 5u32) & 31) << 8u32)) == position && high >> 10u32 == 0)) by(bit_vector);
    }
    out
}
