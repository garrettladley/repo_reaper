//! Turn 64 rows of 64 membership bits into columns.
//!
//! ```
//! use repo_reaper_search_kernel::bit_matrix::transpose64;
//!
//! // Each row lists the terms of one document. Each column lists the documents of one term.
//! let mut bits = [0; 64];
//! bits[0] = 0b011;
//! bits[1] = 0b110;
//! transpose64(&mut bits);
//! assert_eq!(bits[..3], [0b01, 0b11, 0b10]);
//! ```

#[cfg(verus_only)]
use vstd::prelude::*;

#[cfg(verus_only)]
verus! {
    pub open spec fn bit(word: u64, column: u64) -> bool {
        (word >> column) & 1 != 0
    }

    /// Bit `r` of row `c` becomes bit `c` of row `r`.
    pub open spec fn transposed(before: Seq<u64>, after: Seq<u64>) -> bool {
        forall|r: u64, c: u64| r < 64 && c < 64 ==>
            #[trigger] bit(after[r as int], c) == bit(before[c as int], r)
    }

    /// Take the `s` bit of `x` from `y`.
    pub open spec fn cross(x: u64, y: u64, s: u64) -> u64 {
        if x & s == y & s { x } else { x ^ s }
    }

    /// One stage swaps a single bit of the row number with the same bit of the column number.
    pub open spec fn exchanged(before: Seq<u64>, after: Seq<u64>, s: u64) -> bool {
        forall|r: u64, c: u64| r < 64 && c < 64 ==>
            #[trigger] bit(after[r as int], c) ==
                bit(before[cross(r, c, s) as int], cross(c, r, s))
    }

    pub open spec fn stage(s: u64, low: u64) -> bool {
        ||| s == 32 && low == 0x00000000ffffffffu64
        ||| s == 16 && low == 0x0000ffff0000ffffu64
        ||| s == 8 && low == 0x00ff00ff00ff00ffu64
        ||| s == 4 && low == 0x0f0f0f0f0f0f0f0fu64
        ||| s == 2 && low == 0x3333333333333333u64
        ||| s == 1 && low == 0x5555555555555555u64
    }

    pub open spec fn changed(a: u64, b: u64, s: u64, low: u64) -> u64 {
        ((a >> s) ^ b) & low
    }

    /// The two halves of a pair of rows after exchanging its off-diagonal bits.
    pub open spec fn paired(before: Seq<u64>, after: Seq<u64>, i: u64, s: u64, low: u64) -> bool {
        let (a, b) = (before[i as int], before[i + s]);
        &&& after[i as int] == a ^ (changed(a, b, s, low) << s)
        &&& after[i + s] == b ^ changed(a, b, s, low)
    }

    proof fn pair_bits(a: u64, b: u64, s: u64, low: u64, c: u64)
        requires stage(s, low), c < 64,
        ensures
            bit(a ^ (changed(a, b, s, low) << s), c) ==
                (if c & s == 0 { bit(a, c) } else { bit(b, c ^ s) }),
            bit(b ^ changed(a, b, s, low), c) ==
                (if c & s == 0 { bit(a, c ^ s) } else { bit(b, c) }),
    {
        let x = changed(a, b, s, low);
        assert(
            ((((a ^ (x << s)) >> c) & 1 != 0) ==
                (if c & s == 0 { (a >> c) & 1 != 0 } else { (b >> (c ^ s)) & 1 != 0 }))
            && ((((b ^ x) >> c) & 1 != 0) ==
                (if c & s == 0 { (a >> (c ^ s)) & 1 != 0 } else { (b >> c) & 1 != 0 }))
        ) by(bit_vector)
            requires
                c < 64, x == ((a >> s) ^ b) & low,
                (s == 32 && low == 0x00000000ffffffffu64)
                    || (s == 16 && low == 0x0000ffff0000ffffu64)
                    || (s == 8 && low == 0x00ff00ff00ff00ffu64)
                    || (s == 4 && low == 0x0f0f0f0f0f0f0f0fu64)
                    || (s == 2 && low == 0x3333333333333333u64)
                    || (s == 1 && low == 0x5555555555555555u64);
    }

    proof fn stage_bits(before: Seq<u64>, after: Seq<u64>, s: u64, low: u64)
        requires
            stage(s, low),
            forall|i: u64| i < 64 && i & s == 0 ==> #[trigger] paired(before, after, i, s, low),
        ensures exchanged(before, after, s),
    {
        assert forall|r: u64, c: u64| r < 64 && c < 64 implies
            #[trigger] bit(after[r as int], c) ==
                bit(before[cross(r, c, s) as int], cross(c, r, s)) by {
            let i = r & !s;
            assert(i < 64 && i & s == 0 && c & s <= s && r & s <= s
                && (r & s == 0 || r & s == s) && (c & s == 0 || c & s == s)
                && (r & s == 0 ==> i == r && r ^ s == add(r, s) && r < 64 - s)
                && (r & s == s ==> r == add(i, s) && r ^ s == i && i < 64 - s)) by(bit_vector)
                requires r < 64, i == r & !s,
                    s == 32 || s == 16 || s == 8 || s == 4 || s == 2 || s == 1;
            assert(paired(before, after, i, s, low));
            pair_bits(before[i as int], before[i + s], s, low, c);
        }
    }

    /// Six swaps exchange every bit of the row and column numbers.
    proof fn all_stages(r: u64, c: u64)
        requires r < 64, c < 64,
        ensures ({
            let (r1, c1) = (cross(r, c, 1), cross(c, r, 1));
            let (r2, c2) = (cross(r1, c1, 2), cross(c1, r1, 2));
            let (r3, c3) = (cross(r2, c2, 4), cross(c2, r2, 4));
            let (r4, c4) = (cross(r3, c3, 8), cross(c3, r3, 8));
            let (r5, c5) = (cross(r4, c4, 16), cross(c4, r4, 16));
            &&& r1 < 64 && c1 < 64 && r2 < 64 && c2 < 64 && r3 < 64 && c3 < 64
            &&& r4 < 64 && c4 < 64 && r5 < 64 && c5 < 64
            &&& cross(r5, c5, 32) == c && cross(c5, r5, 32) == r
        }),
    {
        let (r1, c1) = (cross(r, c, 1), cross(c, r, 1));
        let (r2, c2) = (cross(r1, c1, 2), cross(c1, r1, 2));
        let (r3, c3) = (cross(r2, c2, 4), cross(c2, r2, 4));
        let (r4, c4) = (cross(r3, c3, 8), cross(c3, r3, 8));
        let (r5, c5) = (cross(r4, c4, 16), cross(c4, r4, 16));
        let (r6, c6) = (cross(r5, c5, 32), cross(c5, r5, 32));
        assert(r1 < 64 && c1 < 64 && r2 < 64 && c2 < 64 && r3 < 64 && c3 < 64
            && r4 < 64 && c4 < 64 && r5 < 64 && c5 < 64 && r6 == c && c6 == r) by(bit_vector)
            requires
                r < 64, c < 64,
                r1 == (if r & 1 == c & 1 { r } else { r ^ 1 }),
                c1 == (if c & 1 == r & 1 { c } else { c ^ 1 }),
                r2 == (if r1 & 2 == c1 & 2 { r1 } else { r1 ^ 2 }),
                c2 == (if c1 & 2 == r1 & 2 { c1 } else { c1 ^ 2 }),
                r3 == (if r2 & 4 == c2 & 4 { r2 } else { r2 ^ 4 }),
                c3 == (if c2 & 4 == r2 & 4 { c2 } else { c2 ^ 4 }),
                r4 == (if r3 & 8 == c3 & 8 { r3 } else { r3 ^ 8 }),
                c4 == (if c3 & 8 == r3 & 8 { c3 } else { c3 ^ 8 }),
                r5 == (if r4 & 16 == c4 & 16 { r4 } else { r4 ^ 16 }),
                c5 == (if c4 & 16 == r4 & 16 { c4 } else { c4 ^ 16 }),
                r6 == (if r5 & 32 == c5 & 32 { r5 } else { r5 ^ 32 }),
                c6 == (if c5 & 32 == r5 & 32 { c5 } else { c5 ^ 32 });
    }

    proof fn same_word(a: u64, b: u64)
        requires forall|c: u64| c < 64 ==> #[trigger] bit(a, c) == bit(b, c),
        ensures a == b,
    {
        assert forall|c: u64| c < 64 implies #[trigger] ((a >> c) & 1) == (b >> c) & 1 by {
            assert(bit(a, c) == bit(b, c));
            let (x, y) = (a >> c, b >> c);
            assert((x & 1 == 0 || x & 1 == 1) && (y & 1 == 0 || y & 1 == 1)) by(bit_vector);
        }
        assert(a == b) by(bit_vector)
            requires forall|c: u64| c < 64 ==> #[trigger] ((a >> c) & 1) == (b >> c) & 1;
    }

    /// Transposing a second time restores every row.
    pub proof fn involution(first: Seq<u64>, second: Seq<u64>, third: Seq<u64>)
        requires
            first.len() == 64, third.len() == 64,
            transposed(first, second), transposed(second, third),
        ensures first == third,
    {
        assert forall|i: int| 0 <= i < 64 implies first[i] == third[i] by {
            let r = i as u64;
            assert forall|c: u64| c < 64 implies #[trigger] bit(first[i], c) == bit(third[i], c) by {
                assert(bit(third[r as int], c) == bit(second[c as int], r));
                assert(bit(second[c as int], r) == bit(first[r as int], c));
            }
            same_word(first[i], third[i]);
        }
        assert(first =~= third);
    }
}

/// Exchange the upper half of each `2 * S` bit field in row `i` with the lower
/// half of the matching field in row `i + S`.
#[inline(always)]
#[cfg_attr(verus_only, verus_spec(
    requires stage(S, LOW), i + S < 64,
    ensures
        paired(old(rows)@, final(rows)@, i as u64, S, LOW),
        forall|k: int| 0 <= k < 64 && k != i && k != i + S ==>
            #[trigger] final(rows)@[k] == old(rows)@[k],
))]
fn exchange<const S: u64, const LOW: u64>(rows: &mut [u64; 64], i: usize) {
    let j = i + S as usize;
    let changed = ((rows[i] >> S) ^ rows[j]) & LOW;
    rows[i] ^= changed << S;
    rows[j] ^= changed;
}

/// List every pair so that each shift and row index is a constant.
macro_rules! exchange_stage {
    ($name:ident, $shift:literal, $low:literal, $($i:literal)*) => {
        #[inline(always)]
        #[cfg_attr(verus_only, verus_spec(
            ensures exchanged(old(rows)@, final(rows)@, $shift),
        ))]
        fn $name(rows: &mut [u64; 64]) {
            $(
                exchange::<$shift, $low>(rows, $i);
            )*
            proof! {
                $(assert(paired(old(rows)@, rows@, $i, $shift, $low));)*
                assert forall|i: u64| i < 64 && i & $shift == 0 implies
                    #[trigger] paired(old(rows)@, rows@, i, $shift, $low) by {
                    assert(i < 64 && i & $shift == 0 ==> $(i == $i ||)* false) by(bit_vector);
                }
                stage_bits(old(rows)@, rows@, $shift, $low);
            }
        }
    };
}

exchange_stage!(
    exchange_32, 32, 0x0000_0000_ffff_ffff,
    0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15
    16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
);
exchange_stage!(
    exchange_16, 16, 0x0000_ffff_0000_ffff,
    0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15
    32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47
);
exchange_stage!(
    exchange_8, 8, 0x00ff_00ff_00ff_00ff,
    0 1 2 3 4 5 6 7 16 17 18 19 20 21 22 23
    32 33 34 35 36 37 38 39 48 49 50 51 52 53 54 55
);
exchange_stage!(
    exchange_4, 4, 0x0f0f_0f0f_0f0f_0f0f,
    0 1 2 3 8 9 10 11 16 17 18 19 24 25 26 27
    32 33 34 35 40 41 42 43 48 49 50 51 56 57 58 59
);
exchange_stage!(
    exchange_2, 2, 0x3333_3333_3333_3333,
    0 1 4 5 8 9 12 13 16 17 20 21 24 25 28 29
    32 33 36 37 40 41 44 45 48 49 52 53 56 57 60 61
);
exchange_stage!(
    exchange_1, 1, 0x5555_5555_5555_5555,
    0 2 4 6 8 10 12 14 16 18 20 22 24 26 28 30
    32 34 36 38 40 42 44 46 48 50 52 54 56 58 60 62
);

/// Transposes a 64 by 64 bit matrix in place.
///
/// Bit `j` of row `i` moves to bit `i` of row `j`, counting from the low bit.
/// Applying the function twice restores the input.
///
/// ```
/// use repo_reaper_search_kernel::bit_matrix::transpose64;
///
/// let mut rows = [0; 64];
/// rows[3] = 1 << 10;
/// let original = rows;
///
/// transpose64(&mut rows);
/// assert_eq!(rows[10], 1 << 3);
/// assert_eq!(rows[3], 0);
///
/// transpose64(&mut rows);
/// assert_eq!(rows, original);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(
    ensures transposed(old(rows)@, final(rows)@),
))]
pub fn transpose64(rows: &mut [u64; 64]) {
    exchange_32(rows);
    exchange_16(rows);
    exchange_8(rows);
    exchange_4(rows);
    exchange_2(rows);
    exchange_1(rows);
    proof! {
        assert forall|r: u64, k: u64| r < 64 && k < 64 implies
            #[trigger] bit(rows@[r as int], k) == bit(old(rows)@[k as int], r) by {
            all_stages(r, k);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::transpose64;

    fn by_bit(rows: &[u64; 64]) -> [u64; 64] {
        let mut out = [0; 64];
        for (i, row) in rows.iter().enumerate() {
            for (j, column) in out.iter_mut().enumerate() {
                *column |= ((row >> j) & 1) << i;
            }
        }
        out
    }

    #[test]
    fn every_single_bit_moves_to_its_transposed_position() {
        for i in 0..64 {
            for j in 0..64 {
                let mut rows = [0; 64];
                rows[i] = 1 << j;
                transpose64(&mut rows);
                let mut expected = [0; 64];
                expected[j] = 1 << i;
                assert_eq!(rows, expected, "row {i}, bit {j}");
            }
        }
    }

    #[test]
    fn dense_matrices_match_bitwise_transpose_and_round_trip() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for _ in 0..4096 {
            let original = std::array::from_fn(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            });
            let mut rows = original;
            transpose64(&mut rows);
            assert_eq!(rows, by_bit(&original));
            transpose64(&mut rows);
            assert_eq!(rows, original);
        }
    }

    quickcheck::quickcheck! {
        fn arbitrary_matrices_match_bitwise_transpose(words: Vec<u64>) -> bool {
            let mut original = [0; 64];
            for (row, word) in original.iter_mut().zip(words) {
                *row = word;
            }
            let mut rows = original;
            transpose64(&mut rows);
            let matches = rows == by_bit(&original);
            transpose64(&mut rows);
            matches && rows == original
        }
    }
}
