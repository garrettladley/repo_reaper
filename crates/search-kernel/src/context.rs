//! Split one context budget across ranked hits without a weight vector.

#[cfg(verus_only)]
use vstd::{arithmetic::div_mod::*, prelude::*};

#[cfg(verus_only)]
verus! {
    pub open spec fn remaining(extra: int, hits: int, after: int) -> int {
        (extra * (hits - after)) / (hits * (after + 1))
    }

    proof fn ordered(extra: int, hits: int, a: int, b: int)
        requires 0 <= extra, 0 < hits, 0 <= a <= b <= hits,
        ensures remaining(extra, hits, b) <= remaining(extra, hits, a),
    {
        assert(0 <= extra * (hits - b) <= extra * (hits - a)) by(nonlinear_arith)
            requires 0 <= extra, 0 <= a <= b <= hits;
        assert(0 < hits * (a + 1) <= hits * (b + 1)) by(nonlinear_arith)
            requires 0 < hits, 0 <= a <= b;
        lemma_div_is_ordered(extra * (hits-b), extra * (hits-a), hits * (a+1));
        lemma_div_is_ordered_by_denominator(extra * (hits-b), hits * (a+1), hits * (b+1));
    }
}

#[inline]
#[cfg_attr(verus_only, verus_spec(left =>
    requires hits > 0, after <= hits,
    ensures left == remaining(extra as int, hits as int, after as int), left <= extra,
))]
fn left_over(extra: usize, hits: usize, after: usize) -> usize {
    proof! {
        assert(usize::MAX <= u64::MAX);
        assert(extra * (hits - after) <= u128::MAX) by(nonlinear_arith)
            requires extra <= u64::MAX, after <= hits <= u64::MAX;
        assert(0 < hits * (after + 1) <= u128::MAX) by(nonlinear_arith)
            requires 0 < hits <= u64::MAX, after <= u64::MAX;
        ordered(extra as int, hits as int, 0, after as int);
        lemma_div_by_multiple(extra as int, hits as int);
        assert(remaining(extra as int, hits as int, 0) == extra);
    }
    let numerator = extra as u128 * (hits - after) as u128;
    let denominator = hits as u128 * (after as u128 + 1);
    (numerator / denominator) as usize
}

/// Allocate at least one line per hit when possible, then distribute the
/// rest in proportion to 1/(r(r+1)) for one-based rank r. Differencing
/// successive remainders keeps rounding from consuming extra lines.
/// The input rank is zero-based. Out-of-range ranks get no excerpt.
#[inline]
#[cfg_attr(verus_only, verus_spec(lines =>
    ensures
        lines <= budget,
        rank >= hits ==> lines == 0,
        rank < hits && budget < hits ==> lines == (if rank < budget { 1usize } else { 0usize }),
        rank < hits && hits <= budget ==> lines >= 1 &&
            lines == 1 + remaining(budget - hits, hits as int, rank as int)
                       - remaining(budget - hits, hits as int, rank + 1),
))]
pub fn context_share(budget: usize, hits: usize, rank: usize) -> usize {
    if rank >= hits {
        return 0;
    }
    if budget < hits {
        return if rank < budget { 1 } else { 0 };
    }
    let extra = budget - hits;
    let before = left_over(extra, hits, rank);
    let after = left_over(extra, hits, rank + 1);
    proof! { ordered(extra as int, hits as int, rank as int, rank + 1); }
    1 + (before - after)
}

#[cfg(test)]
mod tests {
    use super::context_share;

    #[test]
    fn at_machine_boundaries() {
        let max = usize::MAX;
        assert_eq!(context_share(max, 0, 0), 0);
        assert_eq!(context_share(max, 1, 0), max);
        assert_eq!(context_share(max, max, max - 1), 1);
        assert_eq!(context_share(max, max - 1, max - 2), 1);
        assert_eq!(context_share(max - 1, max, max - 1), 0);
        assert_eq!(context_share(max, max, max), 0);
    }

    quickcheck::quickcheck! {
        fn exact_partition(budget: usize, count: u8) -> bool {
            let hits = usize::from(count);
            let mut sum = 0u128;
            for rank in 0..hits {
                let lines = context_share(budget, hits, rank);
                if (lines > 0) != (rank < budget) { return false; }
                sum += lines as u128;
            }
            sum == (if hits == 0 { 0 } else { budget as u128 })
                && context_share(budget, hits, hits) == 0
        }
    }
}
