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

/// An occurrence on line `end - 1` contributes to windows starting in
/// `start..end`. The previous occurrence has already covered earlier starts.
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

/// Return the earliest maximizer of the inclusive prefix sum. Returns zero
/// for an empty input. The accumulator holds every possible slice sum.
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
    use super::{best_prefix, new_coverage_start};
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
