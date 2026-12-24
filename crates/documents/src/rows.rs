//! Most files have id == slot. Only displaced rows need an extra lookup.
//! Sparse IDs from a snapshot never determine how much memory we allocate.

use std::collections::HashMap;

use repo_reaper_types::DocId;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};

use crate::DocumentMetadata;

#[derive(Debug, Clone, Default)]
pub(crate) struct Rows {
    data: Vec<DocumentMetadata>,
    moved: HashMap<DocId, usize>,
}

impl Rows {
    pub fn with_capacity(count: usize) -> Self {
        Self {
            data: Vec::with_capacity(count),
            ..Self::default()
        }
    }

    /// Adopt the decoded records as-is. Each ID either owns its natural
    /// slot or appears exactly once in the displacement table, never both.
    pub fn from_vec(data: Vec<DocumentMetadata>) -> Option<Self> {
        let mut moved = HashMap::new();
        for (i, row) in data.iter().enumerate() {
            let slot = row.id.as_u32() as usize;
            if slot != i
                && (data.get(slot).is_some_and(|other| other.id == row.id)
                    || moved.insert(row.id, i).is_some())
            {
                return None;
            }
        }
        Some(Self { data, moved })
    }

    #[inline]
    fn slot(&self, id: DocId) -> Option<usize> {
        let slot = id.as_u32() as usize;
        if self.data.get(slot).is_some_and(|row| row.id == id) {
            Some(slot)
        } else {
            self.moved.get(&id).copied()
        }
    }

    #[inline]
    pub fn get(&self, id: DocId) -> Option<&DocumentMetadata> {
        self.data.get(self.slot(id)?)
    }

    pub fn get_mut(&mut self, id: DocId) -> Option<&mut DocumentMetadata> {
        let slot = self.slot(id)?;
        self.data.get_mut(slot)
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn values(&self) -> std::slice::Iter<'_, DocumentMetadata> {
        self.data.iter()
    }

    pub fn insert(&mut self, row: DocumentMetadata) -> bool {
        if self.slot(row.id).is_some() {
            return false;
        }
        let slot = self.data.len();
        if slot != row.id.as_u32() as usize {
            self.moved.insert(row.id, slot);
        }
        self.data.push(row);
        true
    }

    pub fn remove(&mut self, id: DocId) -> Option<DocumentMetadata> {
        let slot = self.slot(id)?;
        let removed = self.data.swap_remove(slot);
        self.moved.remove(&id);
        if let Some(row) = self.data.get(slot) {
            if slot == row.id.as_u32() as usize {
                self.moved.remove(&row.id);
            } else {
                self.moved.insert(row.id, slot);
            }
        }
        Some(removed)
    }
}

// Keep the original map wire format. Rebuild the auxiliary lookup on load.
impl Serialize for Rows {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(self.values().map(|doc| (doc.id, doc)))
    }
}

impl<'de> Deserialize<'de> for Rows {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let docs =
            std::collections::BTreeMap::<DocId, DocumentMetadata>::deserialize(deserializer)?;
        let mut rows = Self::with_capacity(docs.len());
        for (id, doc) in docs {
            if id != doc.id || !rows.insert(doc) {
                return Err(D::Error::custom("inconsistent document ID"));
            }
        }
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, path::PathBuf};

    use repo_reaper_types::{DocId, FileType};

    use super::{DocumentMetadata, Rows};

    fn row(id: u32) -> DocumentMetadata {
        DocumentMetadata {
            id: DocId::from_u32(id),
            path: PathBuf::from(format!("{id}.rs")),
            token_length: 1,
            file_size_bytes: 2,
            file_type: FileType::UnknownText,
            field_lengths: Default::default(),
            field_spans: Vec::new(),
            features: Vec::new(),
            quality_signals: Default::default(),
        }
    }

    #[test]
    fn natural_and_displaced_duplicates_are_rejected_in_either_order() {
        for ids in [[0, 0], [1, 1], [7, 7], [u32::MAX, u32::MAX]] {
            assert!(Rows::from_vec(ids.into_iter().map(row).collect()).is_none());
        }
    }

    quickcheck::quickcheck! {
        fn adopting_rows_matches_incremental_insertion(ids: Vec<u8>) -> bool {
            let records = ids.into_iter().map(|x| row(u32::from(x))).collect::<Vec<_>>();
            let mut baseline = Rows::default();
            let valid = records.iter().all(|r| baseline.insert(r.clone()));
            let Some(mut rows) = Rows::from_vec(records) else { return !valid; };
            if !valid || rows.data != baseline.data || rows.moved != baseline.moved {return false;}
            while let Some(first) = baseline.values().next() {
                let id = first.id;
                if baseline.remove(id) != rows.remove(id) {return false;}
            }
            rows.is_empty() && rows.moved.is_empty()
        }
    }

    #[test]
    fn removing_a_row_may_restore_the_last_to_its_natural_position() {
        let mut rows = Rows::default();
        for id in [2, u32::MAX - 1, 0] {
            assert!(rows.insert(row(id)));
        }
        assert_eq!(rows.remove(DocId::from_u32(2)), Some(row(2)));
        assert_eq!(rows.moved.len(), 1);
        assert_eq!(rows.get(DocId::from_u32(0)), Some(&row(0)));
        assert_eq!(
            rows.remove(DocId::from_u32(u32::MAX - 1)),
            Some(row(u32::MAX - 1))
        );
        assert!(rows.moved.is_empty());
        assert_eq!(rows.len(), 1);
    }

    quickcheck::quickcheck! {
        fn edits_match_an_independent_map(ops: Vec<(u8, bool)>) -> bool {
            let mut rows = Rows::default();
            let mut map = HashMap::new();
            for (key, insert) in ops {
                let id = match key {
                    255 => u32::MAX - 1,
                    k => u32::from(k % 16),
                };
                let doc = row(id);
                let id = doc.id;
                if insert {
                    if rows.insert(doc.clone()) != map.insert(id,doc).is_none() {return false;}
                } else if rows.remove(id) != map.remove(&id) {return false;}
                if rows.len() != map.len() || rows.get(id) != map.get(&id)
                    || map.iter().any(|(id,doc)| rows.get(*id) != Some(doc)) {return false;}
                if rows.data.iter().enumerate().any(|(slot,doc)| rows.moved.get(&doc.id).copied()
                    != (slot != doc.id.as_u32() as usize).then_some(slot)) {return false;}
            }
            let wire = serde_json::to_string(&rows).unwrap();
            let decoded: HashMap<DocId, DocumentMetadata> = serde_json::from_str(&wire).unwrap();
            let old_wire = serde_json::to_string(&map).unwrap();
            let restored: Rows = serde_json::from_str(&old_wire).unwrap();
            decoded == map && restored.len() == map.len() &&
                map.iter().all(|(id,doc)| restored.get(*id) == Some(doc))
        }
    }
}
