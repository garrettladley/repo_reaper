//! Bounds and validation for packed, sparse field postings.

#[cfg(verus_only)]
use vstd::prelude::*;

/// Common posting counts fit in two words. Zero frequency is reserved
/// for the out-of-line representation, including empty synthetic rows.
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out.is_some() <==> (length <= u32::MAX && 0 < frequency <= u32::MAX),
        out matches Some(pair) ==> (pair.0 == length && pair.1 == frequency && pair.1 > 0),
))]
pub fn narrow_counts(length: usize, frequency: usize) -> Option<(u32, u32)> {
    if length > u32::MAX as usize || frequency > u32::MAX as usize || frequency == 0 {
        None
    } else {
        Some((length as u32, frequency as u32))
    }
}

/// Leave unindexed positions between disconnected source regions. A
/// proximity window up to this width cannot span an omitted interval.
pub const REGION_GAP: u32 = 8;

#[cfg(verus_only)]
verus! {
    pub open spec fn separation(left: int, right: int) -> int { right - left }
}

#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out.is_some() <==> used + REGION_GAP <= u32::MAX,
        out matches Some(next) ==> (
            next == used + REGION_GAP &&
            forall|left: int, right: int| left < used && next <= right ==>
                #[trigger] separation(left, right) > REGION_GAP
        ),
))]
pub fn next_region(used: usize) -> Option<usize> {
    if used > (u32::MAX - REGION_GAP) as usize {
        return None;
    }
    Some(used + REGION_GAP as usize)
}

#[cfg(verus_only)]
verus! {
    pub open spec fn gap_sum(gaps: Seq<u32>, n:int) -> int
        decreases n,
    {
        if n <= 0 { 0 }
        else { gap_sum(gaps,n-1) + gaps[n-1] }
    }

    pub open spec fn valid_run(first:u32, gaps:Seq<u32>, last:u32) -> bool {
        &&& first <= last
        &&& forall|i:int| 0 <= i < gaps.len() ==> (
            #[trigger] gaps[i] > 0 && first + gap_sum(gaps,i+1) <= last
        )
    }
}

/// Pack a field number and its last possible position into one word. Larger
/// fields stay in the ordinary multiword format without rounding or clamping.
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out.is_some() <==> (field < 16 && last <= u32::MAX / 16),
        out matches Some(key) ==> (key % 16 == field && key / 16 == last),
))]
pub fn inline_field(field: u32, last: u32) -> Option<u32> {
    if field >= 16 || last > u32::MAX / 16 {
        return None;
    }
    Some(last * 16 + field)
}

/// The low four bits always name the field. Zero occurrences are
/// reserved to distinguish an uncompressed header.
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out.is_some() <==> (field < 16 && last < 1048576 && gaps < 255),
        out matches Some(key) ==> (key >= 16 && key % 16 == field &&
            (key / 16) % 256 == gaps + 1 && key / 4096 == last),
))]
pub fn short_header(field: u32, last: u32, gaps: u32) -> Option<u32> {
    if field >= 16 || last >= 1048576 || gaps >= 255 {
        return None;
    }
    Some(field + 16 * (gaps + 1) + 4096 * last)
}

#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out.is_some() <==> (key / 16) % 256 != 0,
        out matches Some(parts) ==> (parts.0 == key % 16 &&
            parts.1 == key / 4096 && parts.2 + 1 == (key / 16) % 256),
))]
pub fn header_parts(key: u32) -> Option<(u32, u32, u32)> {
    let n = (key / 16) % 256;
    if n == 0 {
        return None;
    }
    Some((key % 16, key / 4096, n - 1))
}

/// Grow a pending key (the extent has not been filled in yet).
/// At 255 occurrences, spill before recording another delta.
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out.is_some() <==> 1 <= key / 16 < 255,
        out matches Some(next) ==> (
            next % 16 == key % 16 && next / 16 == key / 16 + 1 && next < 4096
        ),
))]
pub fn extend_header(key: u32) -> Option<u32> {
    if key / 16 == 0 || key / 16 >= 255 {
        return None;
    }
    Some(key + 16)
}

/// Four header words followed by exactly `gaps` deltas. Never add an
/// untrusted count to an offset before validating the remaining space.
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out.is_some() <==> 4 + gaps <= available,
        out matches Some(n) ==> (4 <= n <= available && n == gaps + 4),
))]
pub fn field_words(available: usize, gaps: u32) -> Option<usize> {
    if available < 4 || gaps as usize > available - 4 {
        return None;
    }
    Some(4 + gaps as usize)
}

/// Check the strictly increasing positions used by fielded indexes. The
/// final position may be on the very last token in the field.
#[cfg_attr(verus_only, verus_spec(ok =>
    ensures ok == valid_run(first, gaps@, last),
))]
pub fn valid_positions(first: u32, gaps: &[u32], last: u32) -> bool {
    if first > last {
        return false;
    }
    let mut current = first;
    let mut i = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            0 <= i <= gaps.len(), first <= current <= last,
            current == first + gap_sum(gaps@, i as int),
            forall|j:int| 0 <= j < i ==> (
                #[trigger] gaps[j] > 0 && first + gap_sum(gaps@,j+1) <= last
            ),
        decreases gaps.len() - i,
    ))]
    while i < gaps.len() {
        let gap = gaps[i];
        proof! { assert(gap_sum(gaps@,i+1) == gap_sum(gaps@,i as int) + gap); }
        if gap == 0 || gap > last - current {
            return false;
        }
        current += gap;
        i += 1;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regions_do_not_wrap() {
        let last = (u32::MAX - REGION_GAP) as usize;
        assert_eq!(next_region(last), Some(u32::MAX as usize));
        assert_eq!(next_region(last + 1), None);
        assert_eq!(next_region(usize::MAX), None);
    }

    quickcheck::quickcheck! {
        fn counts_match_checked_conversions(n: usize, f: usize) -> bool {
            narrow_counts(n,f) == u32::try_from(n).ok()
                .zip(u32::try_from(f).ok().filter(|v|*v!=0))
        }
        fn checked_positions_match_wide_arithmetic(first: u32, gaps: Vec<u32>, last: u32) -> bool {
            let end = gaps.iter().fold(u128::from(first), |n,&g| n + u128::from(g));
            valid_positions(first,&gaps,last) == (!gaps.contains(&0) && end <= u128::from(last))
        }
    }

    #[test]
    fn boundaries_and_truncation() {
        assert_eq!(inline_field(15, u32::MAX / 16), Some(u32::MAX));
        assert_eq!(inline_field(16, 0), None);
        assert_eq!(inline_field(0, u32::MAX / 16 + 1), None);
        assert_eq!(field_words(3, 0), None);
        assert_eq!(field_words(6, 3), None);
        assert_eq!(field_words(7, 3), Some(7));
        assert!(!valid_positions(u32::MAX, &[1], u32::MAX));
        assert!(valid_positions(0, &[u32::MAX], u32::MAX));
    }

    #[test]
    fn pending_headers_cover_every_field_and_count() {
        for field in 0..16 {
            let mut pending = field + 16;
            for gaps in 0..255 {
                assert_eq!(short_header(field, 0, gaps), Some(pending));
                for limit in [0, 1, 1048575] {
                    let key = short_header(field, limit, gaps).unwrap();
                    assert_eq!(header_parts(key), Some((field, limit, gaps)));
                }
                if gaps == 254 {
                    assert!(extend_header(pending).is_none());
                } else {
                    pending = extend_header(pending).unwrap();
                }
            }
            assert!(header_parts(field).is_none());
            assert!(short_header(field, 1048576, 0).is_none());
            assert!(short_header(field, 0, 255).is_none());
        }
        assert!(short_header(16, 0, 0).is_none());
    }
}
