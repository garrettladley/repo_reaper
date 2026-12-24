//! Bounds and validation for packed, sparse field postings.

#[cfg(verus_only)]
use vstd::prelude::*;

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
}
