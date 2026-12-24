//! A large run only counts as superlinear if the growth outpaces the
//! increase in the relevant input (query, pattern or corpus bytes).

use std::{hint::black_box, time::Instant};

use serde::Serialize;

#[derive(Clone, Copy)]
pub struct Settings {
    pub samples: u8,
    pub floor_us: u32,
    pub factor: u32,
}

#[derive(Serialize)]
pub struct Timing {
    pub stage: &'static str,
    pub small_units: u64,
    pub large_units: u64,
    pub small_ns: u64,
    pub large_ns: u64,
    pub normalized_growth: f64,
    pub votes: u8,
    pub flagged: bool,
}

fn sample<T>(f: &mut impl FnMut() -> T, repeats: u32) -> u64 {
    let start = Instant::now();
    for _ in 0..repeats {
        black_box(f());
    }
    u64::try_from(start.elapsed().as_nanos() / u128::from(repeats))
        .unwrap_or(u64::MAX)
        .max(1)
}

fn repeats<T>(f: &mut impl FnMut() -> T) -> u32 {
    // Cap short groups so a cheap miss doesn't dominate the campaign.
    (12_000 / sample(f, 1)).clamp(1, 32) as u32
}

fn vote(s: Settings, units: [u64; 2], ns: [u64; 2]) -> bool {
    let [a, b] = units.map(u128::from);
    let [x, y] = ns.map(u128::from);
    b * 2 >= 3 * a
        && y >= u128::from(s.floor_us) * 1000
        && y * a >= x.saturating_mul(b).saturating_mul(u128::from(s.factor))
}

impl Settings {
    pub fn time<A, B>(
        self,
        stage: &'static str,
        units: [usize; 2],
        mut small: impl FnMut() -> A,
        mut large: impl FnMut() -> B,
    ) -> Timing {
        let [a, b] = units.map(|size| size.max(1) as u64);
        let left = repeats(&mut small);
        let right = repeats(&mut large);
        let n = usize::from(self.samples);
        let mut xs = [0; 31];
        let mut ys = [0; 31];
        let mut votes = 0;
        for i in 0..n {
            if i % 2 == 0 {
                xs[i] = sample(&mut small, left);
                ys[i] = sample(&mut large, right);
            } else {
                ys[i] = sample(&mut large, right);
                xs[i] = sample(&mut small, left);
            }
            votes += u8::from(vote(self, [a, b], [xs[i], ys[i]]));
        }
        xs[..n].sort_unstable();
        ys[..n].sort_unstable();
        let (small_ns, large_ns) = (xs[n / 2], ys[n / 2]);
        Timing {
            stage,
            small_units: a,
            large_units: b,
            small_ns,
            large_ns,
            normalized_growth: (large_ns as f64 * a as f64) / (small_ns as f64 * b as f64),
            votes,
            flagged: 3 * votes >= 2 * self.samples && vote(self, [a, b], [small_ns, large_ns]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controlled_growth_requires_size_and_cost() {
        let s = Settings {
            samples: 5,
            floor_us: 100,
            factor: 2,
        };
        assert!(!vote(s, [10, 40], [30_000, 120_000]));
        assert!(vote(s, [10, 40], [30_000, 240_000]));
        assert!(!vote(s, [10, 40], [1, 99_999]));
        assert!(!vote(s, [10, 10], [1, 2_000_000]));
        assert!(!vote(s, [10, 40], [u64::MAX, u64::MAX]));
    }
}
