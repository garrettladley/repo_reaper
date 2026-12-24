//! A query owns its accumulator. Parallelism belongs between independent searches.

use std::collections::HashMap;

use repo_reaper_types::DocId;

#[derive(Default)]
pub struct ScoreAccumulator {
    rows: Vec<(DocId, f64)>,
    slots: Slots,
}

#[derive(Default)]
pub(crate) struct Slots {
    dense: Vec<u32>,
    sparse: HashMap<DocId, u32>,
}

impl ScoreAccumulator {
    pub fn with_hint(documents: usize, longest_list: usize) -> Self {
        // For rare terms avoid clearing a document-sized table. IDs can have
        // holes after deletions, so outliers always use the sparse map.
        let dense = if longest_list.saturating_mul(16) >= documents {
            vec![u32::MAX; documents]
        } else {
            Vec::new()
        };
        Self {
            rows: Vec::with_capacity(longest_list.min(documents)),
            slots: Slots {
                dense,
                sparse: HashMap::new(),
            },
        }
    }

    #[inline]
    pub fn add(&mut self, id: DocId, contribution: f64) {
        let slot = match self.slots.dense.get_mut(id.as_u32() as usize) {
            Some(slot) => slot,
            None => self.slots.sparse.entry(id).or_insert(u32::MAX),
        };
        if let Some(row) = self.rows.get_mut(*slot as usize) {
            row.1 += contribution;
        } else {
            *slot = u32::try_from(self.rows.len()).expect("one row per document ID");
            self.rows.push((id, contribution));
        }
    }

    pub(crate) fn multiply(&mut self, id: DocId, factor: f64) {
        if let Some(row) = self.slots.get_mut(id, &mut self.rows) {
            row.1 *= factor;
        }
    }

    pub fn get(&self, id: &DocId) -> Option<&f64> {
        self.rows.get(self.slots.index(*id)?).map(|row| &row.1)
    }

    pub(crate) fn into_parts(self) -> (Vec<(DocId, f64)>, Slots) {
        (self.rows, self.slots)
    }
}

impl Slots {
    // u32::MAX cannot index a row until all 2^32 IDs are present.
    // A checked slice access therefore handles both an empty slot and
    // the last representable row, with no reserved document ID.
    fn index(&self, id: DocId) -> Option<usize> {
        self.dense
            .get(id.as_u32() as usize)
            .or_else(|| self.sparse.get(&id))
            .map(|slot| *slot as usize)
    }

    pub(crate) fn get_mut<'a, T>(&self, id: DocId, rows: &'a mut [T]) -> Option<&'a mut T> {
        rows.get_mut(self.index(id)?)
    }
}

impl IntoIterator for ScoreAccumulator {
    type Item = (DocId, f64);
    type IntoIter = std::vec::IntoIter<Self::Item>;

    fn into_iter(self) -> Self::IntoIter {
        self.rows.into_iter()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use repo_reaper_types::DocId;

    use super::ScoreAccumulator;

    #[test]
    fn empty_dense_slots_and_sparse_outliers_do_not_alias() {
        let mut scores = ScoreAccumulator::with_hint(64, 8);
        let compact = DocId::from_u32(1);
        let absent = DocId::from_u32(31);
        let outlier = DocId::from_u32(u32::MAX);
        scores.add(outlier, 3.0);
        scores.add(compact, 2.0);
        scores.multiply(absent, 5.0);
        scores.multiply(outlier, 7.0);
        assert_eq!(scores.get(&absent), None);
        let (mut rows, slots) = scores.into_parts();
        assert_eq!(slots.get_mut(absent, &mut rows), None);
        assert_eq!(slots.get_mut(compact, &mut rows).unwrap().1, 2.0);
        assert_eq!(slots.get_mut(outlier, &mut rows).unwrap().1, 21.0);
    }

    quickcheck::quickcheck! {
        fn sparse_and_dense_match_flat_map(entries: Vec<(u8, i16)>) -> bool {
            let mut sparse = ScoreAccumulator::with_hint(256, 2);
            let mut dense = ScoreAccumulator::with_hint(128, 15);
            let mut reference = HashMap::new();
            for (raw, value) in entries {
                let id = DocId::from_u32(if raw == 255 {u32::MAX} else {raw.into()});
                *reference.entry(id).or_insert(0.0) += f64::from(value);
                sparse.add(id, f64::from(value));
                dense.add(id, f64::from(value));
                let other = DocId::from_u32(u32::from(raw / 2));
                sparse.multiply(other, -0.5);
                dense.multiply(other, -0.5);
                if let Some(score) = reference.get_mut(&other) { *score *= -0.5; }
                if sparse.get(&id) != reference.get(&id) || dense.get(&id) != reference.get(&id) { return false; }
            }
            for id in (0..256).map(DocId::from_u32) {
                if sparse.get(&id) != reference.get(&id) || dense.get(&id) != reference.get(&id) { return false; }
            }
            let compact = dense.into_iter().collect::<Vec<_>>();
            compact.len() == reference.len() &&
                compact.into_iter().collect::<HashMap<_,_>>() == reference &&
                sparse.into_iter().collect::<HashMap<_,_>>() == reference
        }
    }
}
