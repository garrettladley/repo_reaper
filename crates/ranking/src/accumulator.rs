//! A query owns its accumulator. Parallelism belongs between independent searches.

use std::collections::HashMap;

use repo_reaper_types::DocId;

/// Running score totals for one query, keyed by document.
///
/// Iterating yields one `(DocId, f64)` pair per document, in the order each was first added.
///
/// ```
/// use repo_reaper_ranking::ScoreAccumulator;
/// use repo_reaper_types::DocId;
///
/// let (first, second) = (DocId::from_u32(7), DocId::from_u32(2));
/// let mut scores = ScoreAccumulator::default();
/// scores.add(first, 1.0);
/// scores.add(second, 0.5);
/// scores.add(first, 2.0);
///
/// let totals: Vec<_> = scores.into_iter().collect();
/// assert_eq!(totals, [(first, 3.0), (second, 0.5)]);
/// ```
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
    /// Returns an empty accumulator sized for an index of `documents` files and a longest posting list of
    /// `longest_list` entries.
    ///
    /// Both are hints: they affect speed and memory, never totals. When the longest list covers at least a
    /// sixteenth of the documents, this allocates a table with one slot per document. Otherwise it uses a map.
    ///
    /// ```
    /// use repo_reaper_ranking::ScoreAccumulator;
    /// use repo_reaper_types::DocId;
    ///
    /// let mut scores = ScoreAccumulator::with_hint(10, 4);
    /// let beyond_the_hint = DocId::from_u32(1_000);
    /// scores.add(beyond_the_hint, 1.5);
    /// assert_eq!(scores.get(&beyond_the_hint), Some(&1.5));
    /// ```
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

    /// Adds `contribution` to the total for `id`, starting from zero.
    ///
    /// ```
    /// use repo_reaper_ranking::ScoreAccumulator;
    /// use repo_reaper_types::DocId;
    ///
    /// let id = DocId::from_u32(3);
    /// let mut scores = ScoreAccumulator::default();
    /// scores.add(id, 1.0);
    /// scores.add(id, 0.25);
    /// assert_eq!(scores.get(&id), Some(&1.25));
    /// ```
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

    /// Returns the total for `id`, or `None` if nothing was ever added for it.
    ///
    /// A document whose contributions sum to zero still has a total.
    ///
    /// ```
    /// use repo_reaper_ranking::ScoreAccumulator;
    /// use repo_reaper_types::DocId;
    ///
    /// let mut scores = ScoreAccumulator::default();
    /// scores.add(DocId::from_u32(0), 0.0);
    /// assert_eq!(scores.get(&DocId::from_u32(0)), Some(&0.0));
    /// assert_eq!(scores.get(&DocId::from_u32(1)), None);
    /// ```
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
