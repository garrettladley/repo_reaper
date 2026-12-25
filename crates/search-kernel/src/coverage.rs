//! Distinct-term coverage of overlapping line windows.

#[cfg(verus_only)]
use vstd::prelude::*;

#[cfg(verus_only)]
verus! {
    pub open spec fn covers(s:int, previous: usize, end:usize, width:usize) -> bool {
        previous <= s && end <= s + width
    }

    pub open spec fn prefix(deltas: Seq<i32>, n: int) -> int
        decreases n,
    {
        if n <= 0 { 0 }
        else { prefix(deltas, n - 1) + deltas[n - 1] }
    }
}

/// Returns the first window that gains a term from its occurrence on line `end - 1`.
///
/// Lines and window starts are 0-based, and a window covers `width` lines. The occurrence
/// newly contributes to windows starting in `start..end`. `previous` is the `end` of the
/// term's prior occurrence, or zero if there is none: earlier starts are already covered.
/// Requires `previous <= end`.
///
/// ```
/// use repo_reaper_search_kernel::new_coverage_start;
///
/// // A first occurrence on line 4 is visible to three-line windows starting at 2, 3 and 4.
/// assert_eq!(new_coverage_start(0, 5, 3), 2);
/// // If line 3 also had the term, only the window starting at line 4 is new.
/// assert_eq!(new_coverage_start(4, 5, 3), 4);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(start =>
    requires previous <= end,
    ensures
        start <= end,
        forall|s: int| 0 <= s < end ==> (start <= s <==> #[trigger] covers(s,previous,end,width)),
))]
pub fn new_coverage_start(previous: usize, end: usize, width: usize) -> usize {
    let left = end.saturating_sub(width);
    if previous > left { previous } else { left }
}

/// Advances a term's latest occurrence to line `end - 1`.
///
/// Returns the first window that can end there and whether the term was absent from that
/// window until now. Returns `None` if `previous == end`, because more occurrences on the
/// same line cannot change coverage. Lines and window starts are 0-based. `previous` is
/// the `end` of the prior occurrence, or zero if there is none. Requires
/// `previous <= end`, `end > 0` and `width > 0`.
///
/// ```
/// use repo_reaper_search_kernel::coverage_event;
///
/// // Three-line windows. Line 4 completes the window starting at line 2.
/// assert_eq!(coverage_event(0, 5, 3), Some((2, true)));
/// // Line 3 is inside that window, so the term was already present.
/// assert_eq!(coverage_event(4, 5, 3), Some((2, false)));
/// assert_eq!(coverage_event(5, 5, 3), None);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    requires 0 < end, previous <= end, width > 0,
    ensures
        out.is_none() == (previous == end),
        out matches Some((start, fresh)) ==> (
            start < end <= start + width &&
            (start > 0 ==> start + width == end) &&
            fresh == covers(start as int, previous, end, width) &&
            (forall|s:int| 0 <= s < start ==> ! #[trigger] covers(s, previous, end, width))
        ),
))]
pub fn coverage_event(previous: usize, end: usize, width: usize) -> Option<(usize, bool)> {
    if previous == end {
        return None;
    }
    let start = end.saturating_sub(width);
    Some((start, previous <= start))
}

/// Returns the 0-based first line of a `lines`-long excerpt around a high-scoring region.
///
/// The region is the `width` lines starting at `best`, in a file of `count` lines. Its
/// center goes one quarter of the way down the display. At either edge, the excerpt
/// shifts just enough to use the full budget. The whole region stays visible. Requires
/// `width <= lines <= count` and `best + width <= count`.
///
/// ```
/// use repo_reaper_search_kernel::display_start;
///
/// // The region's center, line 52, is five lines into a twenty-line excerpt.
/// assert_eq!(display_start(100, 20, 50, 4), 47);
/// // Near the edges the excerpt stays inside the file.
/// assert_eq!(display_start(100, 20, 1, 4), 0);
/// assert_eq!(display_start(100, 20, 96, 4), 80);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(start =>
    requires width <= lines <= count, best + width <= count,
    ensures
        start <= best,
        best + width <= start + lines,
        start + lines <= count,
        start > 0 ==> start + lines / 4 <= best + width / 2,
        start < best && start + lines < count ==> start + lines / 4 >= best + width / 2,
))]
pub fn display_start(count: usize, lines: usize, best: usize, width: usize) -> usize {
    let leading = (lines / 4).saturating_sub(width / 2);
    let first = best.saturating_sub(leading);
    let last = count.saturating_sub(lines);
    if first > last { last } else { first }
}

/// Returns the index at which the running sum of `deltas` first reaches its maximum.
///
/// The sum includes the element at the returned index. Returns zero for an empty input.
/// The accumulator holds every possible slice sum, so it cannot overflow.
///
/// ```
/// use repo_reaper_search_kernel::best_prefix;
///
/// // The running sums are 2, 1, 4, 0 and 4. The earlier peak wins.
/// assert_eq!(best_prefix(&[2, -1, 3, -4, 4]), 2);
/// assert_eq!(best_prefix(&[]), 0);
/// ```
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        deltas.len() == 0 ==> out == 0,
        deltas.len() > 0 ==> out < deltas.len(),
        forall|j:int| 0 <= j < deltas.len() ==>
            #[trigger] prefix(deltas@,j+1) <= prefix(deltas@,out+1),
        forall|j:int| 0 <= j < out ==>
            #[trigger] prefix(deltas@,j+1) < prefix(deltas@,out+1),
))]
pub fn best_prefix(deltas: &[i32]) -> usize {
    if deltas.is_empty() {
        return 0;
    }
    let mut sum = deltas[0] as i128;
    let mut peak = sum;
    let mut best = 0;
    let mut i = 1;
    proof! {
        reveal_with_fuel(prefix, 2);
        assert(prefix(deltas@,1) == deltas[0]);
    }
    #[cfg_attr(verus_only, verus_spec(
        invariant
            0 <= best < i <= deltas.len(),
            -2147483648int * i <= sum <= 2147483647int * i,
            sum == prefix(deltas@,i as int),
            peak == prefix(deltas@,best+1),
            forall|j:int| 0 <= j < i ==> #[trigger] prefix(deltas@,j+1) <= peak,
            forall|j:int| 0 <= j < best ==> #[trigger] prefix(deltas@,j+1) < peak,
        decreases deltas.len() - i,
    ))]
    while i < deltas.len() {
        sum += deltas[i] as i128;
        proof! { assert(prefix(deltas@,i+1) == sum); }
        if sum > peak {
            peak = sum;
            best = i;
        }
        i += 1;
    }
    best
}

#[cfg(test)]
mod tests {
    use super::{best_prefix, display_start, new_coverage_start};

    #[test]
    fn display_uses_the_full_budget_at_both_edges() {
        assert_eq!(display_start(100, 21, 1, 7), 0);
        assert_eq!(display_start(100, 21, 25, 7), 23);
        assert_eq!(display_start(100, 21, 93, 7), 79);
        assert_eq!(
            display_start(usize::MAX, 1, usize::MAX - 1, 1),
            usize::MAX - 1
        );
        assert_eq!(display_start(usize::MAX, usize::MAX, 0, usize::MAX), 0);
    }

    quickcheck::quickcheck! {
        fn display_keeps_focus(count:usize, lines:usize, width:usize, best:usize)->bool {
            let lines = lines.min(count);
            let width = width.min(lines);
            let best = best.min(count-width);
            let first = display_start(count, lines, best, width);
            let center = best + width/2;
            let expected = center.saturating_sub(lines/4).min(best).min(count-lines);
            first == expected && first<=best && best+width<=first+lines && first+lines<=count
        }
    }

    quickcheck::quickcheck! {
        fn matches_exhaustive_prefix_oracle(deltas: Vec<i32>) -> bool {
            let score = |n:usize| deltas[..=n].iter().map(|&x| i128::from(x)).sum::<i128>();
            let best = best_prefix(&deltas);
            (0..deltas.len()).all(|i| score(i) <= score(best) && (i >= best || score(i) < score(best)))
        }
    }

    #[test]
    fn extreme_widths_and_ties() {
        assert_eq!(new_coverage_start(0, usize::MAX, usize::MAX), 0);
        assert_eq!(new_coverage_start(4, 5, 4), 4);
        assert_eq!(new_coverage_start(1, 9, 0), 9);
        assert_eq!(best_prefix(&[i32::MIN, i32::MIN, i32::MAX, 1]), 0);
        assert_eq!(best_prefix(&[5, 0, -2, 3, 0]), 3);
    }
}
