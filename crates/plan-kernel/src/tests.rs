use std::collections::BTreeSet;

use super::*;

fn exact_literal(chars: &[char]) -> Plan {
    let set: BTreeSet<_> = chars.array_windows().copied().map(Trigram).collect();
    if set.is_empty() {
        Plan::All
    } else {
        Plan::And(set.into_iter().collect())
    }
}

#[test]
fn windows_match_an_independent_set_even_at_unicode_boundaries() {
    // Include both ends of the scalar range and both sides of the surrogate gap.
    let alphabet = [
        '\0',
        'A',
        'a',
        'ß',
        'λ',
        '中',
        '\u{d7ff}',
        '\u{e000}',
        '🦀',
        char::MAX,
    ];
    let mut state = 0x7fc1_7a83_923f_1a45_u64;
    for n in [0, 1, 2, 3, 64, 65, 66, 67, 68, 127, 256, 4096, 65536] {
        for width in [1, 4, alphabet.len()] {
            let chars = (0..n)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    alphabet[(state >> 32) as usize % width]
                })
                .collect::<Vec<_>>();
            assert_eq!(string_plan(&chars), exact_literal(&chars));
        }
    }
}

#[test]
fn switches_only_after_enough_distinct_windows() {
    let mut chars = vec!['x'; 16_384];
    for c in (0..=INSERT_LIMIT as u32).rev() {
        chars.push(char::from_u32(c).unwrap());
        assert_eq!(string_plan(&chars), exact_literal(&chars));
    }
    chars.extend(std::iter::repeat_n('x', 16_384));
    assert_eq!(string_plan(&chars), exact_literal(&chars));
}

#[test]
fn repeated_input_uses_bounded_storage() {
    let Plan::And(v) = string_plan(&vec!['x'; 65_536]) else {
        panic!("expected a trigram");
    };
    assert_eq!(v, [Trigram(['x'; 3])]);
    assert!(v.capacity() <= INSERT_LIMIT);
}

#[test]
fn periodic_input_keeps_only_one_cycle_of_trigrams() {
    for period in [1, 2, 3, 63, 64, 65, 127, 256, 4096] {
        let chars = (0..65_536)
            .map(|i| char::from_u32(0x10000 + i % period).unwrap())
            .collect::<Vec<_>>();
        let actual = string_plan(&chars);
        assert_eq!(actual, exact_literal(&chars));
        let Plan::And(v) = actual else {
            panic!("expected a trigram set");
        };
        assert_eq!(v.len(), period as usize);
        assert!(v.capacity() <= 2 * v.len().max(2));
    }
}

#[test]
fn a_partial_repeat_preserves_windows_crossing_the_mismatch() {
    for period in [1, 2, 3, 7, 23, 63, 65, 127] {
        for shared in 0..=48 {
            let mut chars = (0..period + shared)
                .map(|i| char::from_u32(0x10000 + i % period).unwrap())
                .collect::<Vec<_>>();
            chars.extend(['X', 'Y', 'Z']);
            assert_eq!(
                runs::repeat_end(&chars, period as usize, 0),
                (if shared < 4 {
                    period
                } else {
                    period + shared - 2
                }) as usize
            );
            assert_eq!(string_plan(&chars), exact_literal(&chars));
        }
    }
}

#[test]
fn repeated_tail_after_a_header_has_exact_windows_and_compact_storage() {
    for (header, period) in [(1, 64), (32, 65), (33, 257), (300, 1024), (302, 1057)] {
        let mut chars = (0..header)
            .map(|i| char::from_u32(i).unwrap())
            .collect::<Vec<_>>();
        chars.extend((0..65_536 - header).map(|i| char::from_u32(0x10000 + i % period).unwrap()));
        let actual = string_plan(&chars);
        assert_eq!(actual, exact_literal(&chars));
        let Plan::And(rows) = actual else {
            panic!("expected trigrams");
        };
        assert!(rows.capacity() < chars.len() / 4);
    }
}

#[test]
fn similar_anchors_and_incomplete_blocks_keep_their_boundary_windows() {
    for header in ["aaaZZZ", "aaZZZ", "abc", "🧑‍💻z"] {
        let mut chars = header.chars().collect::<Vec<_>>();
        chars.extend(header.chars().take(3).cycle().take(4093));
        for n in 0..16 {
            chars.push(char::from_u32(0x10000 + n).unwrap());
            assert_eq!(string_plan(&chars), exact_literal(&chars));
        }
    }
}

#[test]
fn every_binary_string_through_twelve_scalars_has_exact_windows() {
    for n in 0..=12 {
        for bits in 0..1 << n {
            let chars = (0..n)
                .map(|i| if bits & (1 << i) == 0 { 'a' } else { 'b' })
                .collect::<Vec<_>>();
            assert_eq!(string_plan(&chars), exact_literal(&chars));
        }
    }
}

#[test]
fn split_literals_require_the_sorted_union_of_both_sets() {
    let literal = |n: usize, mut state: u64| {
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                char::from_u32(0x10000 + (state >> 43) as u32 % 127).unwrap()
            })
            .collect::<Vec<_>>()
    };
    for n in [0, 2, 3, 17, 18, 19, 257, 4096] {
        let left = literal(n, 17);
        for m in [0, 3, 17, 18, 19, 65, 4096] {
            for seed in [17, 31] {
                let right = literal(m, seed);
                let words = left
                    .array_windows()
                    .chain(right.array_windows())
                    .copied()
                    .map(Trigram)
                    .collect::<BTreeSet<_>>();
                let expected = if words.is_empty() {
                    Plan::All
                } else {
                    Plan::And(words.into_iter().collect())
                };
                let shape = Shape::Concat(vec![
                    Shape::Literal(left.clone()),
                    Shape::Opaque,
                    Shape::Literal(right),
                ]);
                assert_eq!(plan(&shape), expected);
            }
        }
    }
}

#[test]
fn every_pair_of_small_sorted_sets_merges_exactly() {
    let values = ['a', 'x', 'λ', '中', '🦀', char::MAX];
    let subset = |mask: u32| {
        values
            .into_iter()
            .enumerate()
            .filter(|(i, _)| mask & (1 << i) != 0)
            .map(|(_, c)| Trigram(['x', c, 'z']))
            .collect::<Vec<_>>()
    };
    for left in 0..1 << values.len() {
        for right in 0..1 << values.len() {
            assert_eq!(
                union::merge(&subset(left), &subset(right)),
                subset(left | right)
            );
        }
    }
}

#[test]
fn capped_alternatives_keep_each_precise_edge_independently() {
    for (vary_start, vary_end) in [(false, true), (true, false), (true, true), (false, false)] {
        let branches: Vec<_> = (0..256)
            .map(|i| {
                let c = char::from_u32(i + 256).unwrap();
                let left = if vary_start { c } else { 'a' };
                let right = if vary_end { c } else { 'b' };
                vec![left, 'x', c, 'y', right]
            })
            .collect();
        let shape = Shape::Alternate(branches.iter().cloned().map(Shape::Literal).collect());
        let Summary::Partial {
            prefixes,
            suffixes,
            plan,
        } = summarize(&shape)
        else {
            panic!("too many alternatives for an exact set");
        };
        assert_eq!(
            prefixes,
            if vary_start {
                unknown_edges()
            } else {
                vec![vec!['a', 'x']]
            }
        );
        assert_eq!(
            suffixes,
            if vary_end {
                unknown_edges()
            } else {
                vec![vec!['y', 'b']]
            }
        );
        assert_eq!(
            plan,
            Plan::Or(branches.iter().map(|chars| exact_literal(chars)).collect())
        );
    }
}
