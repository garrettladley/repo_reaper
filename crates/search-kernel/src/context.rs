//! Redistribute unused lines without reading ahead or retaining excerpts.

#[cfg(verus_only)]
use vstd::{arithmetic::div_mod::*, prelude::*};

/// Reserve one line per hit where possible. Of the extra lines, give this
/// hit three fifths plus its equal share of the other two fifths. Round
/// in favor of the current hit. The last hit can use the entire balance.
#[inline]
#[cfg_attr(verus_only, verus_spec(lines =>
    ensures
        lines <= budget,
        hits == 0 ==> lines == 0,
        0 < hits && budget < hits ==> lines == (if budget == 0 { 0usize } else { 1usize }),
        0 < hits <= budget ==> 1 <= lines <= 1 + budget - hits &&
            lines == 1 + budget - hits - (2 * (budget - hits) * (hits - 1)) / (5 * hits),
        hits == 1 ==> lines == budget,
))]
fn shared_limit(budget: usize, hits: usize) -> usize {
    if hits == 0 || budget == 0 {
        return 0;
    }
    if hits == 1 {
        return budget;
    }
    if budget < hits {
        return 1;
    }
    let extra = budget - hits;
    proof! {
        assert(usize::MAX <= u64::MAX);
        assert(0 <= 2 * extra * (hits - 1) <= u128::MAX) by(nonlinear_arith)
            requires 0 < hits, 0 <= extra, hits + extra <= u64::MAX;
        assert(2 * extra * (hits - 1) <= extra * (5 * hits)) by(nonlinear_arith)
            requires 0 < hits, 0 <= extra;
        lemma_div_is_ordered(2 * extra * (hits - 1), extra * (5 * hits), 5 * hits);
        lemma_div_by_multiple(extra as int, 5 * hits);
    }
    let deferred = 2 * extra as u128 * (hits - 1) as u128 / (5 * hits as u128);
    1 + extra - deferred as usize
}

/// Track a fixed per-hit limit or a shared budget across a ranked answer.
/// Call `consume` once per hit, including hits without an excerpt.
#[derive(Debug)]
pub struct LineBudget {
    lines: usize,
    hits: usize,
    shared: bool,
}

#[cfg(verus_only)]
verus! {
    impl LineBudget {
        pub closed spec fn hits(&self) -> int { self.hits as int }
        pub closed spec fn lines(&self) -> int { self.lines as int }
        pub closed spec fn shared(&self) -> bool { self.shared }
    }
}

#[cfg_attr(verus_only, verus_verify)]
impl LineBudget {
    #[cfg_attr(verus_only, verus_spec(out =>
        ensures out.hits() == hits, out.shared() == total.is_some(),
            total.is_some() ==> out.lines() == total.unwrap(),
            total.is_none() ==> out.lines() == per_hit,
    ))]
    pub fn new(per_hit: usize, total: Option<usize>, hits: usize) -> Self {
        Self {
            lines: total.unwrap_or(per_hit),
            hits,
            shared: total.is_some(),
        }
    }

    #[cfg_attr(verus_only, verus_spec(out =>
        ensures out <= self.lines(), self.hits() == 0 ==> out == 0,
            self.hits() > 0 && !self.shared() ==> out == self.lines(),
            self.hits() > 0 && self.lines() > 0 ==> out > 0,
            self.shared() && 0 < self.hits() <= self.lines() ==> out <= 1 + self.lines() - self.hits(),
            self.shared() && self.hits() > self.lines() && self.lines() > 0 ==> out == 1,
            self.hits() == 1 ==> out == self.lines(),
    ))]
    pub fn limit(&self) -> usize {
        if self.shared {
            shared_limit(self.lines, self.hits)
        } else if self.hits == 0 {
            0
        } else {
            self.lines
        }
    }

    #[cfg_attr(verus_only, verus_spec(
        ensures final(self).shared() == old(self).shared(),
            final(self).hits() == if old(self).hits() > 0 { old(self).hits() - 1 } else { 0int },
            !old(self).shared() ==> final(self).lines() == old(self).lines(),
            old(self).shared() && used <= old(self).lines() ==>
                final(self).lines() + used == old(self).lines(),
            old(self).shared() && used > old(self).lines() ==> final(self).lines() == 0,
    ))]
    pub fn consume(&mut self, used: usize) {
        self.hits = self.hits.saturating_sub(1);
        if self.shared {
            self.lines = self.lines.saturating_sub(used);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{LineBudget, shared_limit};

    #[test]
    fn unused_lines_reach_later_hits() {
        let mut budget = LineBudget::new(21, Some(34), 3);
        assert_eq!(budget.limit(), 24);
        budget.consume(1);
        assert_eq!(budget.limit(), 26);
        budget.consume(0);
        assert_eq!(budget.limit(), 33);
        budget.consume(33);
        assert_eq!(budget.limit(), 0);
        let mut fixed = LineBudget::new(21, None, 2);
        fixed.consume(1);
        assert_eq!(fixed.limit(), 21);
        fixed.consume(0);
        assert_eq!(fixed.limit(), 0);
    }

    #[test]
    fn at_machine_boundaries() {
        let max = usize::MAX;
        assert_eq!(shared_limit(max, 0), 0);
        assert_eq!(shared_limit(max, 1), max);
        assert_eq!(shared_limit(max, max), 1);
        assert_eq!(shared_limit(max, max - 1), 2);
        assert_eq!(shared_limit(max - 1, max), 1);
        assert!(shared_limit(max, max / 2) <= max / 2 + 2);
    }

    quickcheck::quickcheck! {
        fn exact_partition(total: usize, count: u8) -> bool {
            let hits = usize::from(count);
            let mut budget = LineBudget::new(0, Some(total), hits);
            let mut sum = 0u128;
            for rank in 0..hits {
                let lines = budget.limit();
                if (lines > 0) != (rank < total) { return false; }
                sum += lines as u128;
                budget.consume(lines);
            }
            sum == (if hits == 0 { 0 } else { total as u128 }) && budget.limit() == 0
        }

        fn account_for_clipping(total: usize, available: Vec<usize>) -> bool {
            let mut budget = LineBudget::new(0, Some(total), available.len());
            let mut spent = 0u128;
            for (i, &capacity) in available.iter().enumerate() {
                let left = total as u128 - spent;
                let hits = (available.len() - i) as u128;
                let extra = left.saturating_sub(hits);
                let grant = 1 + (extra * (3 * hits + 2)).div_ceil(5 * hits);
                let lines = budget.limit();
                if lines as u128 != grant.min(left) { return false; }
                let used = capacity.min(lines);
                spent += used as u128;
                budget.consume(used);
            }
            budget.limit() == 0 && spent <= total as u128
        }
    }
}
