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
