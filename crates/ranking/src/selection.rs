//! Prefer higher scores, breaking ties by ascending relative path.

use std::{cmp::Ordering, collections::BinaryHeap};

use repo_reaper_documents::{DocumentMetadata, StaticQualitySignals};

use crate::Score;

pub(crate) struct Candidate<'a> {
    pub metadata: &'a DocumentMetadata,
    pub score: f64,
}

impl Candidate<'_> {
    fn add_prior(&mut self) {
        self.score += self.metadata.quality_signals.prior_score();
    }

    pub(crate) fn into_score(self) -> Score {
        Score {
            doc_path: self.metadata.path.clone(),
            score: self.score,
        }
    }
}

impl Ord for Candidate<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.metadata.path.cmp(&other.metadata.path))
    }
}

impl PartialOrd for Candidate<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Candidate<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Candidate<'_> {}

/// The max-heap root is the worst retained file, including the path tie-break.
/// For large cutoffs partition once instead of maintaining a large heap.
pub(crate) fn best(mut rows: Vec<Candidate<'_>>, k: usize) -> Vec<Candidate<'_>> {
    if k <= 32 && k * 4 < rows.len() {
        let mut heap = BinaryHeap::<Candidate<'_>>::with_capacity(k);
        for mut row in rows {
            if heap.len() < k {
                row.add_prior();
                heap.push(row);
            } else if let Some(mut worst) = heap.peek_mut() {
                // Keep ties for the path comparison. Unordered values fall
                // through to the same total order as a full sort.
                if row.score + StaticQualitySignals::MAX_PRIOR < worst.score {
                    continue;
                }
                row.add_prior();
                if row < *worst {
                    *worst = row;
                }
            }
        }
        return heap.into_sorted_vec();
    }
    for row in &mut rows {
        row.add_prior();
    }
    if k < rows.len() {
        rows.select_nth_unstable(k);
        rows.truncate(k);
    }
    rows.sort_unstable();
    rows
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};

    use super::*;

    fn check(scores: &[f64], limits: &[usize]) -> bool {
        check_with_flags(scores, limits, &[])
    }

    fn check_with_flags(scores: &[f64], limits: &[usize], flags: &[u8]) -> bool {
        let mut docs = DocumentRegistry::new();
        // Increasing tied scores and decreasing paths both force heap replacement.
        for id in (0..scores.len()).rev() {
            let name = format!("s{:05}.unknown", id);
            if let Some(&bits) = flags.get(id) {
                let quality = StaticQualitySignals {
                    vendor: bits & 1 != 0,
                    test: bits & 2 != 0,
                    generated: bits & 4 != 0,
                    entry_point: bits & 8 != 0,
                    config_or_manifest: bits & 16 != 0,
                    readme: bits & 32 != 0,
                    public_entry_point: bits & 64 != 0,
                    reference_count: usize::from(bits >> 4),
                    file_depth: usize::from(bits & 7),
                    ..Default::default()
                };
                docs.insert_or_update_with_fields(
                    PathBuf::from(name),
                    1,
                    40,
                    repo_reaper_types::FileType::UnknownText,
                    Default::default(),
                    quality,
                );
            } else {
                docs.insert_or_update(PathBuf::from(name), 1, 40);
            }
        }
        let rows = || {
            docs.iter()
                .zip(scores)
                .map(|(metadata, &score)| Candidate { metadata, score })
                .collect::<Vec<_>>()
        };
        let mut reference = rows();
        for row in &mut reference {
            row.score += row.metadata.quality_signals.prior_score();
        }
        reference.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then(a.metadata.path.cmp(&b.metadata.path))
        });
        limits.iter().all(|&k| {
            let actual = best(rows(), k);
            actual.len() == k.min(scores.len())
                && actual.iter().zip(&reference).all(|(a, b)| {
                    a.metadata.id == b.metadata.id && a.score.to_bits() == b.score.to_bits()
                })
        })
    }

    #[test]
    fn equal_scores_and_ordered_inputs_match_a_full_sort() {
        let limits = [
            0,
            1,
            3,
            10,
            31,
            32,
            33,
            63,
            64,
            65,
            511,
            512,
            513,
            usize::MAX,
        ];
        assert!(check(&vec![1.0; 512], &limits));
        // Adding the maximum prior rounds back to the input score.
        assert!(check(&vec![2.0_f64.powi(60); 512], &limits));
        let mut scores = (0..512).map(f64::from).collect::<Vec<_>>();
        assert!(check(&scores, &limits));
        scores.reverse();
        assert!(check(&scores, &limits));
        assert!(check(&[], &limits));
    }

    quickcheck::quickcheck! {
        fn bounded_priors_match_full_sort(input: Vec<(i8, u8)>) -> bool {
            let (scores,flags): (Vec<_>,Vec<_>) = input.iter().map(|&(value, bits)| (f64::from(value)/32.0, bits)).unzip();
            check_with_flags(&scores, &[1, 3, 10], &flags)
        }

        fn arbitrary_score_bits_match_full_sort(bits:Vec<u64>, k:u8)->bool {
            let scores=bits.into_iter().map(f64::from_bits).collect::<Vec<_>>();
            check(&scores,&[1,3,usize::from(k)])
        }
    }
}
