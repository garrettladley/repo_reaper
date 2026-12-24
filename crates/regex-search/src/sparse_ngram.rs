use std::collections::BTreeSet;

use repo_reaper_search_kernel::previous_at_least;

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct SparseNgram(pub(crate) String);

/// Emit every interval whose interior pair weights are strictly below
/// both edges. The two linear passes emit at most three intervals per pair.
/// Equal edge weights are handled by the forward pass.
fn intervals(mut weights: Vec<u32>, mut emit: impl FnMut(usize, usize)) {
    for (end, link) in previous_at_least(&weights).into_iter().enumerate() {
        emit(end, end);
        if link != 0 {
            emit(link - 1, end);
        }
    }
    weights.reverse();
    let n = weights.len();
    for (i, link) in previous_at_least(&weights).into_iter().enumerate() {
        if link != 0 && weights[i] < weights[link - 1] {
            emit(n - 1 - i, n - link);
        }
    }
}

pub(crate) fn sparse_ngrams(content: &str) -> Vec<SparseNgram> {
    let chars = content.chars().collect::<Vec<_>>();
    let mut grams = BTreeSet::new();
    intervals(pair_weights(&chars), |start, end| {
        grams.insert(SparseNgram(chars[start..=end + 1].iter().collect()));
    });
    grams.into_iter().collect()
}

pub(crate) fn sparse_covering_ngrams(content: &str) -> Vec<SparseNgram> {
    let chars = content.chars().collect::<Vec<_>>();
    let weights = pair_weights(&chars);
    let mut farthest = vec![0; weights.len()];
    intervals(weights, |start, end| {
        farthest[start] = farthest[start].max(end);
    });
    let mut grams = BTreeSet::new();
    let mut start = 0;
    while start < farthest.len() {
        let end = farthest[start];
        grams.insert(SparseNgram(chars[start..=end + 1].iter().collect()));
        start = end + 1;
    }
    grams.into_iter().collect()
}

fn pair_weights(chars: &[char]) -> Vec<u32> {
    chars
        .windows(2)
        .map(|pair| pair_weight(pair[0], pair[1]))
        .collect()
}

fn pair_weight(left: char, right: char) -> u32 {
    let mut hash = 0x811c_9dc5_u32;
    hash = mix_char(hash, left);
    mix_char(hash, right)
}

fn mix_char(mut hash: u32, char_: char) -> u32 {
    hash ^= char_ as u32;
    hash = hash.wrapping_mul(0x0100_0193);
    hash ^ (hash >> 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exhaustive(weights: &[u32]) -> Vec<(usize, usize)> {
        let mut expected = Vec::new();
        for i in 0..weights.len() {
            for j in i..weights.len() {
                if (i + 1..j).all(|k| weights[k] < weights[i].min(weights[j])) {
                    expected.push((i, j));
                }
            }
        }
        expected
    }

    fn check(weights: Vec<u32>) {
        let expected = exhaustive(&weights);
        let mut actual = Vec::new();
        let n = weights.len();
        intervals(weights, |i, j| actual.push((i, j)));
        assert!(actual.len() <= 3 * n);
        actual.sort_unstable();
        assert_eq!(actual, expected);
    }

    #[test]
    fn all_ternary_inputs_through_nine_pairs() {
        for len in 0..=9 {
            for mut number in 0..3u32.pow(len) {
                check(
                    (0..len)
                        .map(|_| {
                            let value = number % 3;
                            number /= 3;
                            value
                        })
                        .collect(),
                );
            }
        }
    }

    quickcheck::quickcheck! {
        fn all_intervals(input: Vec<u32>) -> bool {
            check(input);
            true
        }

        fn covering_keys_occur_in_every_superstring(prefix:String, text:String, suffix:String) -> bool {
            let corpus = sparse_ngrams(&format!("{prefix}{text}{suffix}"));
            sparse_covering_ngrams(&text).iter().all(|key|corpus.binary_search(key).is_ok())
        }
    }
}
