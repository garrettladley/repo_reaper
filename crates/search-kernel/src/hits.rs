//! One occurrence per field. A 64-bit word holds up to three slots, then
//! a four-bit count. The first field is always in the low four bits.

#[cfg(verus_only)]
use vstd::prelude::*;

/// Constructed only by `hit_width`. A field extent and its position use
/// the same number of bits.
#[derive(Copy, Clone)]
pub struct HitWidth(u32);

#[cfg(verus_only)]
verus! {
    impl HitWidth {
        pub closed spec fn bits(self) -> u32 { self.0 }
    }
}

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

/// Prepend a slot. Returning `None` requests the wide, lossless format.
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    requires width(size.bits()),
    ensures
        out.is_some() <==> (field < 16 && pos <= last && last < (1u32 << size.bits())
            && tail <= (u64::MAX >> ((4 + 2 * size.bits()) as u32))),
        out matches Some(word) ==> head(word,size.bits()) == (field,last,pos,tail),
))]
pub fn prepend_hit(size: HitWidth, field: u32, last: u32, pos: u32, tail: u64) -> Option<u64> {
    let w = size.0;
    let step = 4 + 2 * w;
    if field >= 16 || pos > last || last >= 1 << w || tail > u64::MAX >> step {
        return None;
    }
    let word =
        u64::from(field) | (u64::from(last) << 4) | (u64::from(pos) << (4 + w)) | (tail << step);
    proof! { inverse(field,last,pos,tail,w); }
    Some(word)
}

/// Return the field, its last possible position, the hit and the suffix.
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    requires width(size.bits()),
    ensures out == head(word,size.bits()),
))]
pub fn pop_hit(word: u64, size: HitWidth) -> (u32, u32, u32, u64) {
    let w = size.0;
    proof! { assert(1u32 << w > 0) by(bit_vector) requires w == 8 || w == 13 || w == 28; }
    let mask = (1u32 << w) - 1;
    (
        word as u32 & 15,
        (word >> 4) as u32 & mask,
        (word >> (4 + w)) as u32 & mask,
        word >> (4 + 2 * w),
    )
}
