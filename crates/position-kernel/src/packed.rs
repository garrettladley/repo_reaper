//! Bounds and validation for packed, sparse field postings.

#[cfg(verus_only)]
use vstd::prelude::*;

/// Narrows a field length and term frequency to `u32`, or returns `None` if either does not fit.
///
/// Common posting counts fit in two words. Zero frequency is reserved
/// for the out-of-line representation, including empty synthetic rows, so it also gives `None`.
///
/// ```
/// use repo_reaper_position_kernel::narrow_counts;
///
/// assert_eq!(narrow_counts(120, 3), Some((120, 3)));
/// assert_eq!(narrow_counts(0, 1), Some((0, 1)));
/// assert_eq!(narrow_counts(120, 0), None);
/// ```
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

/// Bit 31, which holds the flag in a tagged count.
pub const FLAG: u32 = 2_147_483_648;

/// Stores `flag` in bit 31 of `count`, or returns `None` unless `count` is in `1..2^31`.
///
/// Keep a one-bit field summary alongside a positive occurrence count.
/// Counts that need all 32 bits retain their separate wide representation.
/// The result is never zero. [`split_count`] reverses it.
///
/// ```
/// use repo_reaper_position_kernel::{split_count, tag_count};
///
/// let code = tag_count(5, true).unwrap();
/// assert_eq!(code, 0x8000_0005);
/// assert_eq!(split_count(code), (5, true));
///
/// assert_eq!(tag_count(5, false), Some(5));
/// assert_eq!(tag_count(0, true), None);
/// assert_eq!(tag_count(1 << 31, false), None);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out.is_some() <==> 0 < count < FLAG,
        out matches Some(code) ==> (
            code != 0 && code % FLAG == count &&
            (code >= FLAG) == flag),
))]
pub fn tag_count(count: u32, flag: bool) -> Option<u32> {
    if count == 0 || count >= FLAG {
        return None;
    }
    Some(if flag { count + FLAG } else { count })
}

/// Splits a code from [`tag_count`] into its count (the low 31 bits) and flag (bit 31).
///
/// Accepts any word. A count of zero means the code did not come from [`tag_count`].
///
/// ```
/// use repo_reaper_position_kernel::split_count;
///
/// assert_eq!(split_count(7), (7, false));
/// assert_eq!(split_count(0x8000_0007), (7, true));
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(pair =>
    ensures pair.0 == code % FLAG, pair.1 == (code >= FLAG),
))]
pub fn split_count(code: u32) -> (u32, bool) {
    (code % FLAG, code >= FLAG)
}

/// Encodes a length as `length + 1`, or returns `None` for lengths of 65,535 and above.
///
/// Preserve zero as a distinct length. A zero code means absent.
///
/// ```
/// use repo_reaper_position_kernel::encode_length;
///
/// assert_eq!(encode_length(0), Some(1));
/// assert_eq!(encode_length(65_534), Some(u16::MAX));
/// assert_eq!(encode_length(65_535), None);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(code =>
    ensures
        code.is_some() <==> length < u16::MAX,
        code matches Some(v) ==> v == length + 1,
))]
pub fn encode_length(length: usize) -> Option<u16> {
    if length >= u16::MAX as usize {
        None
    } else {
        Some(length as u16 + 1)
    }
}

/// Decodes a length from [`encode_length`], or returns `None` for the zero code meaning absent.
///
/// ```
/// use repo_reaper_position_kernel::{decode_length, encode_length};
///
/// assert_eq!(encode_length(42).and_then(decode_length), Some(42));
/// assert_eq!(decode_length(1), Some(0));
/// assert_eq!(decode_length(0), None);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(length =>
    ensures
        length.is_none() <==> code == 0,
        length matches Some(v) ==> v + 1 == code,
))]
pub fn decode_length(code: u16) -> Option<usize> {
    if code == 0 {
        None
    } else {
        Some(code as usize - 1)
    }
}

/// Number of unindexed positions between disconnected source regions. A
/// proximity window up to this width cannot span an omitted interval.
pub const REGION_GAP: u32 = 8;

#[cfg(verus_only)]
verus! {
    pub open spec fn separation(left: int, right: int) -> int { right - left }
}

/// Returns the first position of a new region, given the end (exclusive) of the previous one.
///
/// That is `used + REGION_GAP`, so every earlier position is more than [`REGION_GAP`] away.
/// Returns `None` if the result would exceed `u32::MAX`.
///
/// ```
/// use repo_reaper_position_kernel::{REGION_GAP, next_region};
///
/// // Positions 0..100 are taken.
/// let start = next_region(100).unwrap();
/// assert_eq!(start, 108);
/// assert!(start - 99 > REGION_GAP as usize);
///
/// assert_eq!(next_region(u32::MAX as usize), None);
/// ```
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

/// Packs a field number and its last possible position into one word, as `last * 16 + field`.
///
/// Returns `None` unless `field < 16` and `last < 2^28`. Larger
/// fields stay in the ordinary multiword format without rounding or clamping.
///
/// ```
/// use repo_reaper_position_kernel::inline_field;
///
/// let key = inline_field(3, 200).unwrap();
/// assert_eq!((key % 16, key / 16), (3, 200));
///
/// assert_eq!(inline_field(16, 200), None);
/// assert_eq!(inline_field(3, 1 << 28), None);
/// ```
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

/// Packs a field number, its last possible position and a gap count into one word.
///
/// From the low end: four bits of `field`, 12 bits of occurrences (`gaps + 1`) and 16 bits of
/// `last`. Returns `None` if `field >= 16`, `last >= 65536` or `gaps >= 4095`.
///
/// The low four bits always name the field. Zero occurrences are
/// reserved to distinguish an uncompressed header. [`header_parts`] reverses the packing.
///
/// ```
/// use repo_reaper_position_kernel::{header_parts, short_header};
///
/// let key = short_header(2, 500, 3).unwrap();
/// assert_eq!(key, 2 + 16 * 4 + 65536 * 500);
/// assert_eq!(header_parts(key), Some((2, 500, 3)));
///
/// assert_eq!(short_header(2, 65536, 3), None);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out.is_some() <==> (field < 16 && last < 65536 && gaps < 4095),
        out matches Some(key) ==> (key >= 16 && key % 16 == field &&
            (key / 16) % 4096 == gaps + 1 && key / 65536 == last),
))]
pub fn short_header(field: u32, last: u32, gaps: u32) -> Option<u32> {
    if field >= 16 || last >= 65536 || gaps >= 4095 {
        return None;
    }
    Some(field + 16 * (gaps + 1) + 65536 * last)
}

/// Splits a [`short_header`] word into its field, last possible position and gap count.
///
/// Returns `None` if the occurrence bits are zero, which marks an uncompressed header.
///
/// ```
/// use repo_reaper_position_kernel::{header_parts, short_header};
///
/// let key = short_header(7, 90, 0).unwrap();
/// assert_eq!(header_parts(key), Some((7, 90, 0)));
/// assert_eq!(header_parts(7), None);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out.is_some() <==> (key / 16) % 4096 != 0,
        out matches Some(parts) ==> (parts.0 == key % 16 &&
            parts.1 == key / 65536 && parts.2 + 1 == (key / 16) % 4096),
))]
pub fn header_parts(key: u32) -> Option<(u32, u32, u32)> {
    let n = (key / 16) % 4096;
    if n == 0 {
        return None;
    }
    Some((key % 16, key / 65536, n - 1))
}

/// Adds one occurrence to a pending [`short_header`] word whose last position is still zero.
///
/// Grow a pending key (the extent has not been filled in yet).
/// At 4095 occurrences, spill before recording another delta: this returns `None`. It also
/// returns `None` if the key has no occurrences or its extent is already set.
///
/// ```
/// use repo_reaper_position_kernel::{extend_header, header_parts, short_header};
///
/// let one = short_header(2, 0, 0).unwrap();
/// let two = extend_header(one).unwrap();
/// assert_eq!(header_parts(two), Some((2, 0, 1)));
///
/// let full = short_header(2, 0, 4094).unwrap();
/// assert_eq!(extend_header(full), None);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out.is_some() <==> 1 <= key / 16 < 4095,
        out matches Some(next) ==> (
            next % 16 == key % 16 && next / 16 == key / 16 + 1 && next < 65536
        ),
))]
pub fn extend_header(key: u32) -> Option<u32> {
    if key / 16 == 0 || key / 16 >= 4095 {
        return None;
    }
    Some(key + 16)
}

/// Packs `words[from..]` two values per word into the front of `words`, returning the words used.
///
/// Compact the suffix starting at `from` into the front of this slice, low half first.
/// The source may overlap its destination. An odd run leaves the last high half zero. Words
/// after the returned count keep stale contents.
///
/// Every input must fit in 16 bits. This is not checked: a larger value corrupts its pair, or
/// panics when overflow checks are on. In field runs
/// each position is bounded by the field's last token, so the limit always holds.
///
/// [`PositionSlice::from_pairs`](crate::PositionSlice::from_pairs) reads the result.
///
/// ```
/// use repo_reaper_position_kernel::{PositionSlice, pack_run};
///
/// // One header word, then the first position 3 and the gaps 4 and 2.
/// let mut words = [99, 3, 4, 2];
/// let used = pack_run(&mut words, 1);
/// assert_eq!(words[..used], [3 + 4 * 65536, 2]);
///
/// let view = PositionSlice::from_pairs(&words[..used], 3).unwrap();
/// assert_eq!(view.positions(), [3, 7, 9]);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(n =>
    requires
        from <= old(words).len(),
        forall|j:int| from <= j < old(words).len() ==> #[trigger] old(words)@[j] < 65536,
    ensures
        final(words).len() == old(words).len(),
        n == (old(words).len() - from + 1) / 2,
        forall|j:int| 0 <= j < n ==> (
            #[trigger] final(words)@[j] % 65536 == old(words)@[from + 2*j] &&
            final(words)@[j] / 65536 == (if from+2*j+1 < old(words).len()
                { old(words)@[from+2*j+1] } else { 0 })
        ),
))]
pub fn pack_run(words: &mut [u32], from: usize) -> usize {
    let mut at = from;
    let mut dst = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            words.len() == old(words).len(), dst <= at <= words.len(),
            from + 2*dst == at || (at == words.len() && from + 2*dst == at+1),
            forall|j:int| from <= j < old(words).len() ==> #[trigger] old(words)@[j] < 65536,
            forall|j:int| at <= j < words.len() ==> #[trigger] words@[j] == old(words)@[j],
            forall|j:int| 0 <= j < dst ==> (
                #[trigger] words@[j] % 65536 == old(words)@[from + 2*j] &&
                words@[j] / 65536 == (if from+2*j+1 < words.len()
                    { old(words)@[from+2*j+1] } else { 0 })
            ),
        decreases words.len() - at,
    ))]
    while at < words.len() {
        let lo = words[at];
        at += 1;
        let mut pair = lo;
        if at < words.len() {
            pair += words[at] * 65536;
            at += 1;
        }
        words[dst] = pair;
        dst += 1;
    }
    dst
}

/// Returns the size in words of an uncompressed field entry, or `None` if it exceeds `available`.
///
/// An entry is four header words followed by exactly `gaps` deltas. Never add an
/// untrusted count to an offset before validating the remaining space.
///
/// ```
/// use repo_reaper_position_kernel::field_words;
///
/// assert_eq!(field_words(10, 3), Some(7));
/// assert_eq!(field_words(6, 3), None);
/// assert_eq!(field_words(10, u32::MAX), None);
/// ```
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

/// Returns whether the decoded positions strictly increase and none exceeds `last`.
///
/// A zero gap (a duplicate) is invalid. Gaps whose sum overflows `u32` are rejected, not wrapped.
/// [`valid_slice`] does the same for a borrowed or packed list.
///
/// ```
/// use repo_reaper_position_kernel::valid_positions;
///
/// // Positions 2, 5 and 9.
/// assert!(valid_positions(2, &[3, 4], 9));
/// assert!(!valid_positions(2, &[3, 4], 8));
/// assert!(!valid_positions(2, &[0], 9));
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(ok =>
    ensures ok == valid_run(first, gaps@, last),
))]
pub fn valid_positions(first: u32, gaps: &[u32], last: u32) -> bool {
    valid_slice(crate::PositionSlice::from_gaps(first, gaps), last)
}

/// Returns whether the positions in `list` strictly increase and none exceeds `last`.
///
/// Check the strictly increasing positions used by fielded indexes. The
/// final position may be on the very last token in the field.
///
/// ```
/// use repo_reaper_position_kernel::{PositionSlice, valid_slice};
///
/// // Positions 3, 7 and 9, packed two values to a word.
/// let words = [3 + 4 * 65536, 2];
/// let list = PositionSlice::from_pairs(&words, 3).unwrap();
/// assert!(valid_slice(list, 9));
/// assert!(!valid_slice(list, 8));
/// ```
#[cfg_attr(verus_only, verus_spec(ok =>
    requires list.well_formed(),
    ensures ok == valid_run(list.start(), list.deltas(), last),
))]
pub fn valid_slice(list: crate::PositionSlice<'_>, last: u32) -> bool {
    let first = list.first();
    let n = list.gap_count();
    if first > last {
        return false;
    }
    let mut current = first;
    let mut i = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            list.well_formed(), n == list.deltas().len(), first == list.start(),
            0 <= i <= n, first <= current <= last,
            current == first + gap_sum(list.deltas(), i as int),
            forall|j:int| 0 <= j < i ==> (
                #[trigger] list.deltas()[j] > 0 && first + gap_sum(list.deltas(),j+1) <= last
            ),
        decreases n - i,
    ))]
    while i < n {
        let gap = list.gap(i);
        proof! { assert(gap_sum(list.deltas(),i+1) == gap_sum(list.deltas(),i as int) + gap); }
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
        fn packed_suffix_preserves_deltas(data: Vec<u16>, prefix: u8, limit: u32) -> bool {
            let start = usize::from(prefix);
            let input: Vec<u32> = data.into_iter().take(4095).map(u32::from).collect();
            let mut words = vec![u32::MAX; start];
            words.extend_from_slice(&input);
            let n = pack_run(&mut words, start);
            let Some((&first, gaps)) = input.split_first() else { return n == 0; };
            let Some(list) = crate::PositionSlice::from_pairs(&words[..n],input.len()) else {return false;};
            let raw = crate::PositionSlice::from_gaps(first, gaps);
            list == raw && n == input.len().div_ceil(2) && list.first() == first &&
                list.gap_count() == gaps.len() && list.gaps().as_ref() == gaps &&
                list.positions() == raw.positions() &&
                valid_slice(list,limit) == valid_positions(first,gaps,limit)
        }

        fn tagged_counts_round_trip(n:u32,flag:bool) -> bool {
            let tagged=tag_count(n,flag);
            tagged.is_some()==(1..1<<31).contains(&n)
                && tagged.is_none_or(|code| code!=0 && split_count(code)==(n,flag))
        }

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
        use crate::PositionSlice;
        assert!(PositionSlice::from_pairs(&[], 0).is_none());
        assert!(PositionSlice::from_pairs(&[0], 3).is_none());
        assert!(PositionSlice::from_pairs(&[0; 2], 1).is_none());
        assert!(PositionSlice::from_pairs(&[1 << 16], 1).is_none());
        assert!(PositionSlice::from_pairs(&[0; 2048], 4096).is_none());
        assert!(PositionSlice::from_pairs(&[], usize::MAX).is_none());
        assert_eq!(
            PositionSlice::from_pairs(&[u32::MAX], 2)
                .unwrap()
                .positions(),
            [65535, 131070]
        );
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
            for gaps in 0..4095 {
                assert_eq!(short_header(field, 0, gaps), Some(pending));
                for limit in [0, 1, 65535] {
                    let key = short_header(field, limit, gaps).unwrap();
                    assert_eq!(header_parts(key), Some((field, limit, gaps)));
                }
                if gaps == 4094 {
                    assert!(extend_header(pending).is_none());
                } else {
                    pending = extend_header(pending).unwrap();
                }
            }
            assert!(header_parts(field).is_none());
            assert!(short_header(field, 65536, 0).is_none());
            assert!(short_header(field, 0, 4095).is_none());
        }
        assert!(short_header(16, 0, 0).is_none());
    }
}
