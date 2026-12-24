mod wire;

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::OnceLock,
};

use repo_reaper_types::{DocId, DocumentFeature, DocumentField, FileType};

use crate::{FieldLengths, StaticQualitySignals, rows::Rows};

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FieldSpan {
    pub field: DocumentField,
    pub start_byte: usize,
    pub end_byte: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DocumentMetadataUpdate {
    pub path: PathBuf,
    pub token_length: usize,
    pub file_size_bytes: u64,
    pub file_type: FileType,
    pub field_lengths: FieldLengths,
    pub field_spans: Vec<FieldSpan>,
    pub features: Vec<DocumentFeature>,
    pub quality_signals: StaticQualitySignals,
}

impl DocumentMetadataUpdate {
    fn unknown_text(path: PathBuf, token_length: usize, file_size_bytes: u64) -> Self {
        let quality_signals = StaticQualitySignals::analyze(&path, "", file_size_bytes);
        Self {
            path,
            token_length,
            file_size_bytes,
            file_type: FileType::UnknownText,
            field_lengths: Default::default(),
            field_spans: Vec::new(),
            features: Vec::new(),
            quality_signals,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DocumentMetadata {
    pub id: DocId,
    pub path: PathBuf,
    pub token_length: usize,
    pub file_size_bytes: u64,
    pub file_type: FileType,
    pub field_lengths: FieldLengths,
    #[serde(default)]
    pub field_spans: Vec<FieldSpan>,
    #[serde(default)]
    pub features: Vec<DocumentFeature>,
    #[serde(default)]
    pub quality_signals: StaticQualitySignals,
}

impl DocumentMetadata {
    fn from_update(id: DocId, update: DocumentMetadataUpdate) -> Self {
        Self {
            id,
            path: update.path,
            token_length: update.token_length,
            file_size_bytes: update.file_size_bytes,
            file_type: update.file_type,
            field_lengths: update.field_lengths,
            field_spans: update.field_spans,
            features: update.features,
            quality_signals: update.quality_signals,
        }
    }

    pub fn into_update(self) -> DocumentMetadataUpdate {
        DocumentMetadataUpdate {
            path: self.path,
            token_length: self.token_length,
            file_size_bytes: self.file_size_bytes,
            file_type: self.file_type,
            field_lengths: self.field_lengths,
            field_spans: self.field_spans,
            features: self.features,
            quality_signals: self.quality_signals,
        }
    }

    pub fn field_length(&self, field: DocumentField) -> usize {
        self.field_lengths.get(field).unwrap_or(0)
    }
}

#[derive(Debug, Clone, Default)]
pub struct DocumentRegistry {
    documents: Rows,
    // An empty map means the rows are in strictly increasing path order.
    path_to_id: HashMap<PathBuf, DocId>,
    next_id: u32,
    total_token_length: u64,
    // Derived data belongs to this version of the registry, never the snapshot.
    field_averages: OnceLock<[f64; DocumentField::ALL.len()]>,
}

pub trait DocumentCatalog {
    fn insert_or_update_record(&mut self, update: DocumentMetadataUpdate) -> DocId;

    fn insert_or_update(
        &mut self,
        path: PathBuf,
        token_length: usize,
        file_size_bytes: u64,
    ) -> DocId {
        self.insert_or_update_record(DocumentMetadataUpdate::unknown_text(
            path,
            token_length,
            file_size_bytes,
        ))
    }

    fn insert_or_update_with_fields(
        &mut self,
        path: PathBuf,
        token_length: usize,
        file_size_bytes: u64,
        file_type: FileType,
        field_lengths: HashMap<DocumentField, usize>,
        quality_signals: StaticQualitySignals,
    ) -> DocId {
        self.insert_or_update_record(DocumentMetadataUpdate {
            path,
            token_length,
            file_size_bytes,
            file_type,
            field_lengths: field_lengths.into(),
            field_spans: Vec::new(),
            features: Vec::new(),
            quality_signals,
        })
    }

    fn insert_or_update_with_features(&mut self, update: DocumentMetadataUpdate) -> DocId {
        self.insert_or_update_record(update)
    }

    fn remove(&mut self, path: &Path) -> Option<DocumentMetadata>;
    fn get(&self, id: DocId) -> Option<&DocumentMetadata>;
    fn iter(&self) -> Box<dyn Iterator<Item = &DocumentMetadata> + '_>;
    fn get_by_path(&self, path: &Path) -> Option<&DocumentMetadata>;
    fn doc_id(&self, path: &Path) -> Option<DocId>;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool;
    fn total_token_length(&self) -> u64;
    fn avg_doc_length(&self) -> f64;
    fn avg_field_length(&self, field: DocumentField) -> f64;
}

impl DocumentRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Rebuild derived maps without changing identifiers after deletions.
    /// The input can be in any order but paths and IDs must each be unique.
    pub fn from_records(records: impl IntoIterator<Item = DocumentMetadata>) -> Option<Self> {
        let mut registry = Self {
            documents: Rows::from_vec(records.into_iter().collect())?,
            ..Self::default()
        };
        let mut ordered = true;
        let mut previous = None;
        for record in registry.documents.values() {
            registry.next_id = registry.next_id.max(record.id.as_u32().checked_add(1)?);
            registry.total_token_length = registry
                .total_token_length
                .checked_add(record.token_length as u64)?;
            if ordered {
                ordered = previous.is_none_or(|p| p < &record.path);
                previous = Some(&record.path);
            }
        }
        if !ordered {
            registry.index_paths();
            if registry.path_to_id.len() != registry.documents.len() {
                return None;
            }
        }
        Some(registry)
    }

    fn index_paths(&mut self) {
        self.path_to_id = self
            .documents
            .values()
            .map(|d| (d.path.clone(), d.id))
            .collect();
    }

    /// Sorted appends need neither a duplicate path nor a hash lookup.
    /// An out-of-order insertion switches to a map once per registry.
    fn claim(&mut self, path: &Path, id: DocId) -> Option<DocId> {
        if self.path_to_id.is_empty() {
            let last = self.documents.values().next_back()?;
            if last.path.as_path() < path {
                return None;
            }
            if let Some(old) = self.doc_id(path) {
                return Some(old);
            }
            self.index_paths();
        }
        use std::collections::hash_map::Entry;
        match self.path_to_id.entry(path.to_owned()) {
            Entry::Occupied(e) => Some(*e.get()),
            Entry::Vacant(e) => {
                e.insert(id);
                None
            }
        }
    }

    pub fn documents_iter(&self) -> impl Iterator<Item = (&DocId, &DocumentMetadata)> {
        self.documents.values().map(|row| (&row.id, row))
    }
}

impl DocumentCatalog for DocumentRegistry {
    fn insert_or_update_record(&mut self, update: DocumentMetadataUpdate) -> DocId {
        self.field_averages.take();
        let id = DocId::from_u32(self.next_id);
        if let Some(id) = self.claim(&update.path, id) {
            if let Some(existing) = self.documents.get_mut(id) {
                self.total_token_length -= existing.token_length as u64;
                self.total_token_length += update.token_length as u64;
                *existing = DocumentMetadata::from_update(id, update);
            }
            return id;
        }

        self.next_id += 1;
        let metadata = DocumentMetadata::from_update(id, update);
        self.total_token_length += metadata.token_length as u64;
        assert!(self.documents.insert(metadata));
        id
    }

    fn remove(&mut self, path: &Path) -> Option<DocumentMetadata> {
        let id = if self.path_to_id.is_empty() {
            let id = self.doc_id(path)?;
            if self.documents.values().next_back()?.id != id {
                // Removing any earlier element moves the last row into its slot.
                self.index_paths();
                self.path_to_id.remove(path);
            }
            id
        } else {
            self.path_to_id.remove(path)?
        };
        let metadata = self.documents.remove(id)?;
        self.field_averages.take();
        self.total_token_length -= metadata.token_length as u64;
        Some(metadata)
    }

    #[inline]
    fn get(&self, id: DocId) -> Option<&DocumentMetadata> {
        self.documents.get(id)
    }

    fn iter(&self) -> Box<dyn Iterator<Item = &DocumentMetadata> + '_> {
        Box::new(self.documents.values())
    }

    fn get_by_path(&self, path: &Path) -> Option<&DocumentMetadata> {
        if self.path_to_id.is_empty() {
            let rows = self.documents.values().as_slice();
            let slot = rows.binary_search_by(|d| d.path.as_path().cmp(path)).ok()?;
            return Some(&rows[slot]);
        }
        self.path_to_id
            .get(path)
            .and_then(|&id| self.documents.get(id))
    }

    fn doc_id(&self, path: &Path) -> Option<DocId> {
        self.get_by_path(path).map(|doc| doc.id)
    }

    fn len(&self) -> usize {
        self.documents.len()
    }

    fn is_empty(&self) -> bool {
        self.documents.is_empty()
    }

    fn total_token_length(&self) -> u64 {
        self.total_token_length
    }

    fn avg_doc_length(&self) -> f64 {
        if self.documents.is_empty() {
            return 0.0;
        }

        self.total_token_length as f64 / self.documents.len() as f64
    }

    fn avg_field_length(&self, field: DocumentField) -> f64 {
        let averages = self.field_averages.get_or_init(|| {
            // At most u32::MAX document IDs, each field length fits in usize.
            let mut totals = [0u128; DocumentField::ALL.len()];
            for metadata in self.documents.values() {
                for (key, length) in metadata.field_lengths.iter() {
                    totals[key as usize] += length as u128;
                }
            }
            let denominator = self.documents.len().max(1) as f64;
            totals.map(|total| total as f64 / denominator)
        });
        averages[field as usize]
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use repo_reaper_types::{ByteSpan, DocumentFeature, DocumentField, FileType};

    use super::{DocumentCatalog, DocumentMetadataUpdate, DocumentRegistry, FieldSpan};
    use crate::StaticQualitySignals;

    #[test]
    fn insert_assigns_compact_document_ids() {
        let mut registry = DocumentRegistry::new();

        let first = registry.insert_or_update(PathBuf::from("a.rs"), 3, 10);
        let second = registry.insert_or_update(PathBuf::from("b.rs"), 5, 20);

        assert_eq!(first.as_u32(), 0);
        assert_eq!(second.as_u32(), 1);
    }

    #[test]
    fn update_preserves_document_id_and_replaces_metadata() {
        let mut registry = DocumentRegistry::new();
        let path = PathBuf::from("a.rs");
        let first = registry.insert_or_update(path.clone(), 3, 10);

        let second = registry.insert_or_update(path.clone(), 7, 30);

        let metadata = registry.get_by_path(&path).unwrap();
        assert_eq!(second, first);
        assert_eq!(metadata.token_length, 7);
        assert_eq!(metadata.file_size_bytes, 30);
        assert_eq!(registry.avg_doc_length(), 7.0);
    }

    #[test]
    fn insert_record_preserves_exportable_features() {
        let mut registry = DocumentRegistry::new();
        let path = PathBuf::from("a.rs");
        let feature = DocumentFeature {
            field: DocumentField::Symbol,
            text: "score_bm25".to_string(),
            span: Some(ByteSpan { start: 3, end: 13 }),
        };
        let span = FieldSpan {
            field: DocumentField::Symbol,
            start_byte: 3,
            end_byte: 13,
        };

        registry.insert_or_update_with_features(DocumentMetadataUpdate {
            path: path.clone(),
            token_length: 7,
            file_size_bytes: 30,
            file_type: FileType::Rust,
            field_lengths: Default::default(),
            field_spans: vec![span.clone()],
            features: vec![feature.clone()],
            quality_signals: StaticQualitySignals::default(),
        });

        let metadata = registry.get_by_path(&path).unwrap();
        assert_eq!(metadata.field_spans, vec![span]);
        assert_eq!(metadata.features, vec![feature]);
    }

    #[test]
    fn remove_deletes_metadata_and_updates_stats() {
        let mut registry = DocumentRegistry::new();
        registry.insert_or_update(PathBuf::from("a.rs"), 3, 10);
        registry.insert_or_update(PathBuf::from("b.rs"), 5, 20);

        let removed = registry.remove(PathBuf::from("a.rs").as_path()).unwrap();

        assert_eq!(removed.path, PathBuf::from("a.rs"));
        assert!(
            registry
                .get_by_path(PathBuf::from("a.rs").as_path())
                .is_none()
        );
        assert_eq!(registry.len(), 1);
        assert_eq!(registry.avg_doc_length(), 5.0);
    }

    #[test]
    fn field_means_match_full_scans_after_each_edit() {
        let mut registry = DocumentRegistry::new();
        for step in 0..256 {
            let path = PathBuf::from(format!("{}.rs", step * 17 % 23));
            if step % 5 == 0 {
                registry.remove(&path);
            } else {
                let mut record = DocumentMetadataUpdate::unknown_text(path, step, 0);
                record
                    .field_lengths
                    .insert(DocumentField::ALL[step % DocumentField::ALL.len()], step);
                registry.insert_or_update_record(record);
            }
            for field in DocumentField::ALL {
                let sum: usize = registry.iter().map(|d| d.field_length(field)).sum();
                let expected = sum as f64 / registry.len().max(1) as f64;
                assert_eq!(registry.avg_field_length(field), expected);
            }
        }
    }
}

#[cfg(test)]
mod paths {
    use std::{
        collections::HashMap,
        path::{Path, PathBuf},
    };

    use repo_reaper_types::DocId;

    use super::{DocumentCatalog, DocumentRegistry};

    #[test]
    fn sorted_appends_replacements_and_tail_removal_do_not_build_a_map() {
        let mut docs = DocumentRegistry::new();
        for (i, name) in ["a/x", "a-b", "b", "zz"].into_iter().enumerate() {
            let id = docs.insert_or_update(PathBuf::from(name), i, 0);
            assert_eq!(docs.doc_id(Path::new(name)), Some(id));
        }
        assert_eq!(
            docs.insert_or_update(PathBuf::from("a//x"), 2, 3),
            DocId::from_u32(0)
        );
        assert!(docs.remove(Path::new("missing")).is_none());
        docs.remove(Path::new("zz")).unwrap();
        assert!(docs.path_to_id.is_empty());
        assert_eq!(docs.len(), 3);
        let id = docs.insert_or_update(PathBuf::from("b/z"), 8, 0);
        assert_eq!(id.as_u32(), 4);
        assert!(docs.path_to_id.is_empty());
        let old = docs.remove(Path::new("a-b")).unwrap();
        assert_eq!(docs.doc_id(Path::new("b/z")), Some(id));
        assert_eq!(docs.path_to_id.len(), 3);
        assert_ne!(docs.insert_or_update(old.path, 1, 0), old.id);
    }

    #[test]
    fn wire_map_covers_sparse_ids_and_rejects_inconsistent_keys() {
        let mut docs = DocumentRegistry::new();
        for name in ["first", "second", "third"] {
            docs.insert_or_update(PathBuf::from(name), 5, 10);
        }
        docs.remove(Path::new("third")).unwrap();
        let mut encoded = serde_json::to_value(&docs).unwrap();
        assert_eq!(encoded["path_to_id"]["second"], 1);
        let mut decoded = serde_json::from_value::<DocumentRegistry>(encoded.clone()).unwrap();
        assert_eq!(
            decoded
                .insert_or_update(PathBuf::from("before"), 3, 1)
                .as_u32(),
            3
        );
        assert_eq!(
            decoded.doc_id(Path::new("second")),
            Some(DocId::from_u32(1))
        );
        encoded["path_to_id"]["second"] = 0.into();
        assert!(serde_json::from_value::<DocumentRegistry>(encoded).is_err());

        let mut records = decoded.iter().cloned().collect::<Vec<_>>();
        records.reverse();
        let rebuilt = DocumentRegistry::from_records(records.clone()).unwrap();
        for doc in &records {
            assert_eq!(rebuilt.get_by_path(&doc.path), Some(doc));
        }
        records[2].path = records[0].path.clone();
        assert!(DocumentRegistry::from_records(records).is_none());
    }

    quickcheck::quickcheck! {
        fn ordered_and_mixed_edits_match_a_path_map(steps: Vec<(u8, u8)>) -> bool {
            let mut docs = DocumentRegistry::new();
            let mut map = HashMap::new();
            let mut next = 0u32;
            for (key, action) in steps {
                let path = PathBuf::from(format!("group/{:02}", key % 19));
                if action % 4 == 0 {
                    if docs.remove(&path).map(|m|m.id) != map.remove(&path) {
                        return false;
                    }
                } else {
                    let expected = *map.entry(path.clone()).or_insert_with(|| {
                        next += 1;
                        DocId::from_u32(next - 1)
                    });
                    if docs.insert_or_update(path, usize::from(action), 0) != expected {
                        return false;
                    }
                }
                if docs.len() != map.len() || map.iter().any(|(p,id)| docs.doc_id(p)!=Some(*id)) {
                    return false;
                }
            }
            true
        }
    }
}
