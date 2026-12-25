//! Incremental line mapping for a monotone stream of byte offsets.

#[cfg(not(verus_only))]
use repo_reaper_one_indexed::OneIndexed;
#[cfg(verus_only)]
use vstd::prelude::*;

#[cfg(verus_only)]
use crate::index::OneIndexed;

#[cfg(verus_only)]
verus! {
    pub open spec fn newlines(bytes: Seq<u8>, end: int) -> int
        decreases end,
    {
        if end <= 0 { 0 }
        else { newlines(bytes, end - 1) + if bytes[end - 1] == 10 { 1int } else { 0int } }
    }

    pub open spec fn cumulative(counts: &[usize]) -> bool {
        forall|i: int, j: int| 0 <= i < j < counts.len() ==>
            #[trigger] counts[i] <= #[trigger] counts[j]
    }
}

/// Given the next LF or the EOF sentinel, return the end of the line
/// body and the next start. Only a CR immediately before an LF is folded.
///
/// `stop` is the index of that LF, or `bytes.len()` for a final line without
/// one. Requires `start <= stop <= bytes.len()`. The body is `start..end`.
///
/// ```
/// use repo_reaper_text_kernel::line_body_end;
///
/// let text = b"one\r\ntwo\r";
/// assert_eq!(line_body_end(text, 0, 4), (3, 5)); // the CR belongs to the line break
/// assert_eq!(line_body_end(text, 5, 9), (9, 9)); // at EOF it belongs to the body
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    requires start <= stop <= bytes.len(),
    ensures
        start <= out.0 <= stop <= out.1 <= bytes.len(),
        stop == bytes.len() ==> out == (stop, stop),
        stop < bytes.len() ==> out.1 == stop + 1,
        out.0 as int == stop as int - if stop < bytes.len() && start < stop &&
            bytes[stop - 1] == 13 { 1int } else { 0int },
))]
pub fn line_body_end(bytes: &[u8], start: usize, stop: usize) -> (usize, usize) {
    if stop == bytes.len() {
        return (stop, stop);
    }
    let end = if start < stop && bytes[stop - 1] == b'\r' {
        stop - 1
    } else {
        stop
    };
    (end, stop + 1)
}

/// Return the length of the prefix that holds only whole lines, including the
/// last LF. At EOF the final line needs no delimiter, so this is the whole
/// input. A zero result before EOF calls for more bytes or a whole-file
/// fallback.
///
/// ```
/// use repo_reaper_text_kernel::line_prefix;
///
/// let buffer = b"first\nsecond\npart";
/// assert_eq!(line_prefix(buffer, false), 13);
/// assert_eq!(line_prefix(buffer, true), 17);
/// assert_eq!(line_prefix(b"no newline yet", false), 0);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(end =>
    ensures
        end <= bytes.len(),
        eof ==> end == bytes.len(),
        !eof && end > 0 ==> bytes[end - 1] == 10,
        forall|i:int| end <= i < bytes.len() ==> #[trigger] bytes[i] != 10,
))]
pub fn line_prefix(bytes: &[u8], eof: bool) -> usize {
    let mut end = bytes.len();
    if eof {
        return end;
    }
    #[cfg_attr(verus_only, verus_spec(
        invariant
            !eof, end <= bytes.len(),
            forall|i:int| end <= i < bytes.len() ==> #[trigger] bytes[i] != 10,
        decreases end,
    ))]
    while end > 0 {
        if bytes[end - 1] == b'\n' {
            return end;
        }
        end -= 1;
    }
    end
}

/// Locate a zero-based newline in cumulative block counts. Return the
/// first block containing it and the zero-based ordinal within that block.
/// A trailing partial block occupies index `counts.len()`.
///
/// `counts[i]` is the number of newlines in blocks `0..=i`, so `counts` must be
/// nondecreasing. A `row` past the last count always lands in the trailing
/// block, whether or not that block has enough newlines. Takes O(log n) time.
///
/// ```
/// use repo_reaper_text_kernel::newline_block;
///
/// // The three blocks hold 2, 0 and 3 newlines.
/// let counts = [2, 2, 5];
/// assert_eq!(newline_block(&counts, 1), (0, 1));
/// assert_eq!(newline_block(&counts, 2), (2, 0));
/// assert_eq!(newline_block(&counts, 6), (3, 1));
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    requires cumulative(counts),
    ensures
        out.0 <= counts.len(),
        forall|i:int| 0 <= i < out.0 ==> #[trigger] counts[i] <= row,
        forall|i:int| out.0 <= i < counts.len() ==> #[trigger] counts[i] > row,
        out.0 == 0 ==> out.1 == row,
        out.0 > 0 ==> counts[out.0 - 1] + out.1 == row,
))]
pub fn newline_block(counts: &[usize], row: usize) -> (usize, usize) {
    let mut lo = 0;
    let mut hi = counts.len();
    #[cfg_attr(verus_only, verus_spec(
        invariant
            lo <= hi <= counts.len(), cumulative(counts),
            forall|i:int| 0 <= i < lo ==> #[trigger] counts[i] <= row,
            forall|i:int| hi <= i < counts.len() ==> #[trigger] counts[i] > row,
        decreases hi - lo,
    ))]
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if counts[mid] <= row {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let prior = if lo == 0 { 0 } else { counts[lo - 1] };
    (lo, row - prior)
}

/// Starting at the known line of `from`, find the line of `to`.
/// Both offsets are exclusive prefix lengths, including for an empty match.
///
/// Only `bytes[from..to]` is scanned, so ascending offsets cost one pass in
/// total. An LF belongs to the line it ends. Requires `from <= to`.
///
/// # Panics
///
/// Panics if `from < to` and `to > bytes.len()`, or if advancing an
/// inconsistent starting line would overflow.
///
/// ```
/// use repo_reaper_one_indexed::OneIndexed;
/// use repo_reaper_text_kernel::advance_line;
///
/// let text = b"one\ntwo\nthree";
/// let line = advance_line(text, 0, 5, OneIndexed::MIN);
/// assert_eq!(line.get(), 2); // offset 5 is the `w` of `two`
/// assert_eq!(advance_line(text, 5, 8, line).get(), 3);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    requires
        from <= to <= bytes.len() < usize::MAX,
        line.value() <= from + 1,
    ensures
        line.value() <= out.value() <= to + 1,
        out.value() == line.value() + newlines(bytes@, to as int) - newlines(bytes@, from as int),
))]
pub fn advance_line(bytes: &[u8], from: usize, to: usize, line: OneIndexed) -> OneIndexed {
    let mut i = from;
    let mut breaks = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            from <= i <= to <= bytes.len() < usize::MAX,
            breaks <= i - from,
            breaks == newlines(bytes@, i as int) - newlines(bytes@, from as int),
        decreases to - i,
    ))]
    while i < to {
        if bytes[i] == 10 {
            breaks += 1;
        }
        proof! {
            assert(newlines(bytes@, i + 1) == newlines(bytes@, i as int) +
                if bytes[i as int] == 10 { 1int } else { 0int });
        }
        i += 1;
    }
    line.checked_add(breaks).expect("line number overflow")
}

/// Map `count` lines starting at `first` to a zero-based, half-open row range.
///
/// Returns `None` if the range is empty or runs past `total` lines.
///
/// ```
/// use repo_reaper_one_indexed::OneIndexed;
/// use repo_reaper_text_kernel::checked_line_range;
///
/// // Lines 3 and 4 of a five-line file.
/// let first = OneIndexed::new(3).unwrap();
/// assert_eq!(checked_line_range(first, 2, 5), Some((2, 4)));
/// assert_eq!(checked_line_range(first, 4, 5), None);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out.is_some() <==> (1 <= count && first.value() + count <= total + 1),
        out matches Some((lo, hi)) ==> (
            lo + 1 == first.value() && lo < hi <= total && hi == lo + count
        ),
))]
pub fn checked_line_range(first: OneIndexed, count: usize, total: usize) -> Option<(usize, usize)> {
    if count == 0 {
        return None;
    }
    let lo = first.to_zero_indexed();
    if lo >= total || count > total - lo {
        return None;
    }
    Some((lo, lo + count))
}

/// Return whether a buffer at line `next` directly continues one of `lines`
/// lines that starts at `first`. Two such nonempty buffers may share a
/// line-range check after a newline.
///
/// `offset` and `at` are the optional byte offsets where the two buffers
/// start, and `bytes` is the length of the earlier one. If `at` is given, it
/// must equal `offset + bytes`, and a missing `offset` fails. If `at` is
/// `None`, only the line numbers are compared.
///
/// ```
/// use repo_reaper_one_indexed::OneIndexed;
/// use repo_reaper_text_kernel::adjacent_lines;
///
/// // Lines 4 and 5 span bytes 100..130, so the next buffer starts at line 6, byte 130.
/// let first = OneIndexed::new(4).unwrap();
/// let next = OneIndexed::new(6).unwrap();
/// assert!(adjacent_lines(first, 2, Some(100), 30, next, Some(130)));
/// assert!(adjacent_lines(first, 2, Some(100), 30, next, None));
/// assert!(!adjacent_lines(first, 2, Some(100), 30, next, Some(131)));
/// assert!(!adjacent_lines(first, 2, Some(100), 30, OneIndexed::new(7).unwrap(), None));
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(ok =>
    ensures ok == (
        first.value() + lines == next.value() &&
        (at.is_none() || (offset.is_some() && offset.unwrap() + bytes == at.unwrap()))
    ),
))]
pub fn adjacent_lines(
    first: OneIndexed,
    lines: usize,
    offset: Option<usize>,
    bytes: usize,
    next: OneIndexed,
    at: Option<usize>,
) -> bool {
    let (first, next) = (first.get(), next.get());
    if next < first || next - first != lines {
        return false;
    }
    match (offset, at) {
        (_, None) => true,
        (None, Some(_)) => false,
        (Some(before), Some(after)) => before <= after && after - before == bytes,
    }
}

/// Number of bytes of the next piece already present at the current end.
/// The two starts are source offsets. A gap starts a fresh group.
///
/// The current piece spans `first..first + length` and the next one holds
/// `incoming` bytes from `next`. The result is at most `incoming`. Pieces that
/// only touch share zero bytes. Returns `None` if `next` is before `first` or
/// leaves a gap after the current end.
///
/// ```
/// use repo_reaper_text_kernel::covered_bytes;
///
/// let mut block = String::from("one\ntwo\n"); // source bytes 10..18
/// let next = "two\nthree\n"; // starts at source byte 14
/// let shared = covered_bytes(10, block.len(), 14, next.len());
/// assert_eq!(shared, Some(4));
/// block.push_str(&next[4..]);
/// assert_eq!(block, "one\ntwo\nthree\n");
///
/// assert_eq!(covered_bytes(10, 8, 18, 5), Some(0));
/// assert_eq!(covered_bytes(10, 8, 19, 5), None);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out.is_some() <==> first <= next <= first + length,
        out matches Some(n) ==> (
            n <= incoming && next + n <= first + length
            && (n == incoming || next + n == first + length)
            && first + length + incoming - n ==
                if first + length >= next + incoming { first + length } else { next + incoming }
        ),
))]
pub fn covered_bytes(first: usize, length: usize, next: usize, incoming: usize) -> Option<usize> {
    if next < first || next - first > length {
        return None;
    }
    let shared = length - (next - first);
    Some(if shared < incoming { shared } else { incoming })
}

/// Rebase a source line to a block of `count` lines starting at `first`.
///
/// Returns `None` for lines outside the block, even when the exclusive
/// block end would overflow.
///
/// ```
/// use repo_reaper_one_indexed::OneIndexed;
/// use repo_reaper_text_kernel::line_in_block;
///
/// // A block of lines 10 through 14.
/// let first = OneIndexed::new(10).unwrap();
/// assert_eq!(line_in_block(first, first, 5), Some(OneIndexed::MIN));
/// assert_eq!(line_in_block(OneIndexed::new(14).unwrap(), first, 5), OneIndexed::new(5));
/// assert_eq!(line_in_block(OneIndexed::new(15).unwrap(), first, 5), None);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out.is_some() <==> (first.value() <= line.value() < first.value() + count),
        out matches Some(i) ==> (1 <= i.value() <= count && i.value() + first.value() == line.value() + 1),
))]
pub fn line_in_block(line: OneIndexed, first: OneIndexed, count: usize) -> Option<OneIndexed> {
    if line.get() < first.get() {
        return None;
    }
    let offset = line.get() - first.get();
    if offset >= count {
        return None;
    }
    Some(OneIndexed::from_zero_indexed(offset))
}

#[cfg(test)]
mod tests {
    use super::{OneIndexed, checked_line_range, line_in_block};

    #[test]
    fn handles_untrusted_block_edges() {
        let last = OneIndexed::MAX;
        assert_eq!(line_in_block(last, last, 2), Some(OneIndexed::MIN));
        assert_eq!(line_in_block(last, OneIndexed::MIN, usize::MAX), Some(last));
        let first = OneIndexed::new(4).unwrap();
        assert_eq!(line_in_block(OneIndexed::MIN, first, 4), None);
        assert_eq!(line_in_block(first, first, 0), None);
        assert_eq!(line_in_block(OneIndexed::new(8).unwrap(), first, 4), None);
    }

    #[test]
    fn no_wrapped_source_ranges() {
        assert_eq!(checked_line_range(OneIndexed::MAX, 2, usize::MAX), None);
        assert_eq!(
            checked_line_range(OneIndexed::MAX, 1, usize::MAX),
            Some((usize::MAX - 1, usize::MAX))
        );
        assert_eq!(
            checked_line_range(OneIndexed::MIN, usize::MAX, usize::MAX),
            Some((0, usize::MAX))
        );
        assert_eq!(checked_line_range(OneIndexed::MIN, 1, 0), None);
        assert_eq!(checked_line_range(OneIndexed::MIN, 0, 1), None);
    }

    quickcheck::quickcheck! {
        fn checkpoint_ordinal(counts:Vec<usize>, row:usize) -> bool {
            let mut counts = counts;
            counts.sort_unstable();
            let n = counts.iter().take_while(|&&c| c <= row).count();
            let prior = counts[..n].last().copied().unwrap_or(0);
            super::newline_block(&counts, row) == (n, row - prior)
        }

        fn overlap_agrees_with_wide_endpoints(a:usize, n:usize, b:usize, m:usize) -> bool {
            let right = a as u128 + n as u128;
            let expected = if a <= b && b as u128 <= right {
                Some((right - b as u128).min(m as u128) as usize)
            } else { None };
            super::covered_bytes(a,n,b,m)==expected
        }

        fn any_partition_has_the_same_lines(raw: Vec<u8>, split: usize) -> bool {
            let bytes = raw.into_iter().map(|x| x % 16).collect::<Vec<_>>();
            let boundary = split % (bytes.len() + 1);
            let line = super::advance_line(&bytes, 0, boundary, OneIndexed::MIN);
            let end = super::advance_line(&bytes, boundary, bytes.len(), line);
            end.to_zero_indexed() == bytes.iter().filter(|&&b| b == b'\n').count()
        }
    }
}
