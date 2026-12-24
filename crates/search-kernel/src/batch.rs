//! Divide an ordered list into batches under a byte budget.

#[cfg(verus_only)]
use vstd::prelude::*;

#[cfg(verus_only)]
verus! {
    pub open spec fn bytes(s: Seq<u64>, count: int) -> int
        decreases count,
    {
        if count <= 0 { 0 } else { bytes(s, count-1) + s[count-1] }
    }
}

/// Consume as many inputs as fit. A single oversized item makes progress
/// on its own. The first unconsumed item would exceed the budget.
#[cfg_attr(verus_only, verus_spec(n =>
    ensures
        n <= sizes.len(),
        sizes.len() > 0 ==> n > 0,
        n > 1 ==> bytes(sizes@, n as int) <= budget,
        n == 1 && bytes(sizes@, 1) > budget ==> sizes@[0] > budget,
        n < sizes.len() ==> bytes(sizes@, n + 1) > budget,
))]
pub fn batch_width(sizes: &[u64], budget: u64) -> usize {
    let mut used = 0u64;
    let mut i = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            i <= sizes.len(),
            used <= budget,
            bytes(sizes@, i as int) == used,
        decreases sizes.len() - i,
    ))]
    while i < sizes.len() {
        proof! { reveal_with_fuel(bytes, 3); }
        if sizes[i] > budget - used {
            return if i == 0 { 1 } else { i };
        }
        used += sizes[i];
        i += 1;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::batch_width;

    quickcheck::quickcheck! {
        fn partitions_cover_every_byte_once(sizes: Vec<u64>, budget: u64) -> bool {
            let mut remaining = sizes.as_slice();
            while !remaining.is_empty() {
                let n = batch_width(remaining, budget);
                if n == 0 || n > remaining.len() { return false; }
                let used: u128 = remaining[..n].iter().copied().map(u128::from).sum();
                if n > 1 && used > u128::from(budget) { return false; }
                if let Some(&next) = remaining.get(n)
                    && used + u128::from(next) <= u128::from(budget) { return false; }
                remaining = &remaining[n..];
            }
            batch_width(remaining, budget) == 0
        }
    }
}
