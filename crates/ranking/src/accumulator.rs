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
    dense: Vec<usize>,
    sparse: HashMap<DocId, usize>,
}

impl ScoreAccumulator {
    pub fn with_hint(documents: usize, longest_list: usize) -> Self {
        // For rare terms avoid clearing a document-sized table. IDs can have
        // holes after deletions, so outliers always use the sparse map.
        let dense = if longest_list.saturating_mul(16) >= documents {
            vec![usize::MAX; documents]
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
            None => self.slots.sparse.entry(id).or_insert(usize::MAX),
        };
        if *slot == usize::MAX {
            *slot = self.rows.len();
            self.rows.push((id, contribution));
        } else {
            self.rows[*slot].1 += contribution;
        }
    }

    pub(crate) fn multiply(&mut self, id: DocId, factor: f64) {
        if let Some(i) = self.slots.get(&id) {
            self.rows[i].1 *= factor;
        }
    }

    pub fn get(&self, id: &DocId) -> Option<&f64> {
        self.slots.get(id).map(|i| &self.rows[i].1)
    }

    pub(crate) fn into_parts(self) -> (Vec<(DocId, f64)>, Slots) {
        (self.rows, self.slots)
    }
}

impl Slots {
    pub(crate) fn get(&self, id: &DocId) -> Option<usize> {
        let slot = self
            .dense
            .get(id.as_u32() as usize)
            .or_else(|| self.sparse.get(id))?;
        (*slot != usize::MAX).then_some(*slot)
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
                if sparse.get(&id) != reference.get(&id) || dense.get(&id) != reference.get(&id) { return false; }
            }
            let compact = dense.into_iter().collect::<Vec<_>>();
            compact.len() == reference.len() &&
                compact.into_iter().collect::<HashMap<_,_>>() == reference &&
                sparse.into_iter().collect::<HashMap<_,_>>() == reference
        }
    }
}
