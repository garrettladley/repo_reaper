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

#[cfg(test)]
mod tests {
    quickcheck::quickcheck! {
        fn any_partition_has_the_same_lines(raw: Vec<u8>, split: usize) -> bool {
            let bytes = raw.into_iter().map(|x| x % 16).collect::<Vec<_>>();
            let boundary = split % (bytes.len() + 1);
            let line = super::advance_line(&bytes, 0, boundary, 1);
            let end = super::advance_line(&bytes, boundary, bytes.len(), line);
            end == 1 + bytes.iter().filter(|&&b| b == b'\n').count()
        }
    }
}
