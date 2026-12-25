//! Committed starts in a left-to-right, nonoverlapping literal scan.

#[cfg(verus_only)]
use vstd::prelude::*;

#[cfg(verus_only)]
verus! {
    pub open spec fn settled(i: int, through: usize, width: usize, available: usize) -> bool {
        i < through || i + width <= available
    }
}

/// Return the first start still eligible after searching `available` bytes.
/// An earlier start either overlaps a reported match or had a complete
/// window in this block. The returned suffix is shorter than one needle.
///
/// `through` is the exclusive end of the last reported match, or zero, and
/// `width` is the needle length in bytes. Requires `through <= available` and
/// `width > 0`.
///
/// ```
/// use repo_reaper_text_kernel::literal_frontier;
///
/// // Searching for "needle" found nothing, but a match may begin in the last five bytes.
/// let block = b"hay hay need";
/// let keep = literal_frontier(block.len(), 0, 6);
/// assert_eq!(&block[keep..], b" need");
///
/// // A match that ended at byte 10 rules out every start before it.
/// assert_eq!(literal_frontier(12, 10, 6), 10);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    requires through <= available, width > 0,
    ensures
        through <= out <= available,
        available - out < width,
        forall|i: int| 0 <= i <= available ==>
            (i < out <==> #[trigger] settled(i, through, width, available)),
))]
pub fn literal_frontier(available: usize, through: usize, width: usize) -> usize {
    if available - through < width {
        through
    } else {
        available - width + 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontier_covers_complete_and_overlapping_starts() {
        for available in 0..=20 {
            for through in 0..=available {
                for width in 1..=24 {
                    let next = literal_frontier(available, through, width);
                    for i in 0..=available {
                        assert_eq!(i < next, i < through || i + width <= available);
                    }
                }
            }
        }
        assert_eq!(literal_frontier(usize::MAX, 0, 1), usize::MAX);
        assert_eq!(literal_frontier(usize::MAX, 0, usize::MAX), 1);
    }
}
