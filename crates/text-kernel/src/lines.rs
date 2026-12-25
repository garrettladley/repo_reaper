//! Incremental line mapping for a monotone stream of byte offsets.

#[cfg(verus_only)]
use vstd::prelude::*;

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

/// Commit whole lines. At EOF the final line needs no delimiter. A zero
/// result before EOF calls for more bytes or a whole-file fallback.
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

/// Starting at the known one-based line of `from`, find the line of `to`.
/// Both offsets are exclusive prefix lengths, including for an empty match.
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    requires
        from <= to <= bytes.len() < usize::MAX,
        1 <= line <= from + 1,
    ensures
        line <= out <= to + 1,
        out == line + newlines(bytes@, to as int) - newlines(bytes@, from as int),
))]
pub fn advance_line(bytes: &[u8], from: usize, to: usize, line: usize) -> usize {
    let mut i = from;
    let mut current = line;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            from <= i <= to <= bytes.len() < usize::MAX,
            line <= current <= i + 1,
            current == line + newlines(bytes@, i as int) - newlines(bytes@, from as int),
        decreases to - i,
    ))]
    while i < to {
        if bytes[i] == 10 {
            current += 1;
        }
        proof! {
            assert(newlines(bytes@, i + 1) == newlines(bytes@, i as int) +
                if bytes[i as int] == 10 { 1int } else { 0int });
        }
        i += 1;
    }
    current
}

/// Map a positive 1-based starting line and nonempty extent to two boundary
/// indices. Validate untrusted coordinates before adding them.
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out.is_some() <==> (1 <= first && 1 <= count && first + count <= total + 1),
        out matches Some((lo, hi)) ==> (
            lo + 1 == first && lo < hi <= total && hi == lo + count
        ),
))]
pub fn checked_line_range(first: usize, count: usize, total: usize) -> Option<(usize, usize)> {
    if first == 0 || count == 0 {
        return None;
    }
    let lo = first - 1;
    if lo >= total || count > total - lo {
        return None;
    }
    Some((lo, lo + count))
}

/// Two nonempty buffers may share a line-range check after a newline.
/// A supplied byte coordinate must be implied by the preceding start.
#[inline]
#[cfg_attr(verus_only, verus_spec(ok =>
    ensures ok == (
        first + lines == next &&
        (at.is_none() || (offset.is_some() && offset.unwrap() + bytes == at.unwrap()))
    ),
))]
pub fn adjacent_lines(
    first: usize,
    lines: usize,
    offset: Option<usize>,
    bytes: usize,
    next: usize,
    at: Option<usize>,
) -> bool {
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

/// Rebase a one-based source line without forming a potentially overflowing
/// exclusive block end. A zero start and an empty block are always invalid.
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out.is_some() <==> (1 <= first && first <= line < first + count),
        out matches Some(i) ==> (1 <= i <= count && i + first == line + 1),
))]
pub fn line_in_block(line: usize, first: usize, count: usize) -> Option<usize> {
    if first == 0 || line < first {
        return None;
    }
    let offset = line - first;
    if offset >= count {
        return None;
    }
    Some(offset + 1)
}

#[cfg(test)]
mod tests {
    #[test]
    fn handles_untrusted_block_edges() {
        use super::line_in_block;
        assert_eq!(line_in_block(usize::MAX, usize::MAX, 2), Some(1));
        assert_eq!(line_in_block(usize::MAX, 1, usize::MAX), Some(usize::MAX));
        assert_eq!(line_in_block(3, 0, 4), None);
        assert_eq!(line_in_block(3, 4, 4), None);
        assert_eq!(line_in_block(8, 4, 4), None);
    }

    #[test]
    fn no_wrapped_source_ranges() {
        use super::checked_line_range;
        assert_eq!(checked_line_range(usize::MAX, 2, usize::MAX), None);
        assert_eq!(
            checked_line_range(usize::MAX, 1, usize::MAX),
            Some((usize::MAX - 1, usize::MAX))
        );
        assert_eq!(
            checked_line_range(1, usize::MAX, usize::MAX),
            Some((0, usize::MAX))
        );
        assert_eq!(checked_line_range(1, 1, 0), None);
        assert_eq!(checked_line_range(0, 1, 1), None);
        assert_eq!(checked_line_range(1, 0, 1), None);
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
            let line = super::advance_line(&bytes, 0, boundary, 1);
            let end = super::advance_line(&bytes, boundary, bytes.len(), line);
            end == 1 + bytes.iter().filter(|&&b| b == b'\n').count()
        }
    }
}
