//! Document records, stable identifiers and corpus length statistics.
//!
//! [`DocumentRegistry`] assigns a [`DocId`] to each path and keeps the totals that length
//! normalization needs. Its operations are methods of the [`DocumentCatalog`] trait.
//!
//! ```
//! use repo_reaper_documents::document_registry::{DocumentCatalog, DocumentRegistry};
//!
//! let mut registry = DocumentRegistry::new();
//! let id = registry.insert_or_update("src/lib.rs".into(), 4, 32);
//!
//! // The same path keeps its identifier and takes the new sizes.
//! assert_eq!(registry.insert_or_update("src/lib.rs".into(), 6, 48), id);
//! assert_eq!(registry.total_token_length(), 6);
//! ```

mod wire;

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::OnceLock,
};

use repo_reaper_types::{DocId, DocumentFeature, DocumentField, FileType};

use crate::{FieldLengths, StaticQualitySignals, rows::Rows};

/// Where the text of one document field sits in the source file.
///
/// Offsets are 0-based and `end_byte` is exclusive, so the pair slices the file contents directly.
/// The registry stores spans as given and never checks them against the file.
///
/// ```
/// use repo_reaper_documents::FieldSpan;
/// use repo_reaper_types::DocumentField;
///
/// let source = "fn score() {}";
/// let span = FieldSpan { field: DocumentField::Symbol, start_byte: 3, end_byte: 8 };
/// assert_eq!(&source[span.start_byte..span.end_byte], "score");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FieldSpan {
    /// Field the text was assigned to.
    pub field: DocumentField,
    /// Offset of the first byte.
    pub start_byte: usize,
    /// Offset just past the last byte.
    pub end_byte: usize,
}

/// Everything a caller supplies to register a document; the catalog adds the [`DocId`].
///
/// The path is the document's key. Registering an update for a known path replaces the whole
/// record, so fields left empty here do not keep their earlier values.
///
/// ```
/// use repo_reaper_documents::{
///     DocumentCatalog, DocumentMetadataUpdate, DocumentRegistry, StaticQualitySignals,
/// };
/// use repo_reaper_types::{DocId, DocumentField, FileType};
///
/// let mut registry = DocumentRegistry::new();
/// let id = registry.insert_or_update_record(DocumentMetadataUpdate {
///     path: "src/lib.rs".into(),
///     token_length: 7,
///     file_size_bytes: 40,
///     file_type: FileType::Rust,
///     field_lengths: [(DocumentField::Content, 7)].into_iter().collect(),
///     field_spans: Vec::new(),
///     features: Vec::new(),
///     quality_signals: StaticQualitySignals::default(),
/// });
/// assert_eq!(id, DocId::from_u32(0));
/// assert_eq!(registry.get(id).unwrap().file_type, FileType::Rust);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DocumentMetadataUpdate {
    /// Key of the document, compared by path component: `a//b` equals `a/b`.
    pub path: PathBuf,
    /// Indexed tokens in the whole document. Not checked against `field_lengths`.
    pub token_length: usize,
    /// Source size in bytes. Not checked against `quality_signals`.
    pub file_size_bytes: u64,
    /// Detected language or format.
    pub file_type: FileType,
    /// Token count of each analyzed field.
    pub field_lengths: FieldLengths,
    /// Source ranges of the extracted fields.
    pub field_spans: Vec<FieldSpan>,
    /// Extracted text such as symbols and imports.
    pub features: Vec<DocumentFeature>,
    /// Path and content signals behind the static ranking prior.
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

/// The record a catalog holds for one document: its [`DocId`] plus the last update.
///
/// When deserializing, `field_spans`, `features` and `quality_signals` may be missing and default
/// to empty.
///
/// ```
/// use std::path::Path;
///
/// use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
///
/// let mut registry = DocumentRegistry::new();
/// let id = registry.insert_or_update("src/lib.rs".into(), 12, 80);
///
/// let metadata = registry.get(id).unwrap();
/// assert_eq!(metadata.id, id);
/// assert_eq!(metadata.path, Path::new("src/lib.rs"));
/// assert_eq!(metadata.token_length, 12);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DocumentMetadata {
    /// Identifier the catalog assigned. Updates to the same path keep it.
    pub id: DocId,
    /// Key of the document, unique within its catalog.
    pub path: PathBuf,
    /// Indexed tokens in the whole document.
    pub token_length: usize,
    /// Source size in bytes.
    pub file_size_bytes: u64,
    /// Detected language or format.
    pub file_type: FileType,
    /// Token count of each analyzed field.
    pub field_lengths: FieldLengths,
    /// Source ranges of the extracted fields.
    #[serde(default)]
    pub field_spans: Vec<FieldSpan>,
    /// Extracted text such as symbols and imports.
    #[serde(default)]
    pub features: Vec<DocumentFeature>,
    /// Path and content signals behind the static ranking prior.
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

    /// Drops the identifier and returns the rest, ready to register in another catalog.
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
    ///
    /// let mut source = DocumentRegistry::new();
    /// source.insert_or_update("a.rs".into(), 3, 10);
    /// source.insert_or_update("b.rs".into(), 5, 20);
    /// let moved = source.remove(Path::new("b.rs")).unwrap();
    /// assert_eq!(moved.id.as_u32(), 1);
    ///
    /// let mut target = DocumentRegistry::new();
    /// let id = target.insert_or_update_record(moved.into_update());
    /// assert_eq!(id.as_u32(), 0);
    /// assert_eq!(target.get(id).unwrap().token_length, 5);
    /// ```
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

    /// Returns the token count of `field`, or 0 if it was not recorded.
    ///
    /// Use [`FieldLengths::get`] to tell a missing field from an empty one.
    ///
    /// ```
    /// use repo_reaper_documents::{DocumentCatalog, DocumentRegistry, StaticQualitySignals};
    /// use repo_reaper_types::{DocumentField, FileType};
    ///
    /// let mut registry = DocumentRegistry::new();
    /// let id = registry.insert_or_update_with_fields(
    ///     "a.rs".into(),
    ///     9,
    ///     40,
    ///     FileType::Rust,
    ///     [(DocumentField::Content, 9)].into(),
    ///     StaticQualitySignals::default(),
    /// );
    ///
    /// let metadata = registry.get(id).unwrap();
    /// assert_eq!(metadata.field_length(DocumentField::Content), 9);
    /// assert_eq!(metadata.field_length(DocumentField::Comment), 0);
    /// ```
    pub fn field_length(&self, field: DocumentField) -> usize {
        self.field_lengths.get(field).unwrap_or(0)
    }
}

/// In-memory [`DocumentCatalog`] with constant-time lookup by identifier.
///
/// Identifiers count up from 0 in insertion order. Removing a document leaves a gap that later
/// insertions do not fill. While documents are added in increasing path order, path lookups are
/// binary searches and need no extra memory. The first insertion out of order, or removal of
/// anything but the last row, builds a hash map from path to identifier.
///
/// Deserialization fails if the rows, path map and token total disagree.
///
/// ```
/// use std::path::Path;
///
/// use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
///
/// let mut registry = DocumentRegistry::new();
/// let main = registry.insert_or_update("src/main.rs".into(), 30, 200);
/// let lib = registry.insert_or_update("src/lib.rs".into(), 10, 90);
///
/// assert_eq!(registry.doc_id(Path::new("src/main.rs")), Some(main));
/// assert_eq!(registry.get(lib).unwrap().token_length, 10);
/// assert_eq!(registry.avg_doc_length(), 20.0);
/// ```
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

/// A set of documents keyed by path, each with a stable identifier and length statistics.
///
/// [`DocumentRegistry`] is the implementation used by the index. Code that only needs lookups or
/// averages can take any catalog.
///
/// ```
/// use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
///
/// fn relative_length(catalog: &impl DocumentCatalog, path: &str) -> Option<f64> {
///     let document = catalog.get_by_path(path.as_ref())?;
///     Some(document.token_length as f64 / catalog.avg_doc_length())
/// }
///
/// let mut registry = DocumentRegistry::new();
/// registry.insert_or_update("a.rs".into(), 30, 100);
/// registry.insert_or_update("b.rs".into(), 10, 50);
/// assert_eq!(relative_length(&registry, "a.rs"), Some(1.5));
/// assert_eq!(relative_length(&registry, "missing.rs"), None);
/// ```
pub trait DocumentCatalog {
    /// Stores `update` under its path and returns the document's identifier.
    ///
    /// A new path gets a new identifier. A known path keeps its identifier and has its whole record
    /// replaced.
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
    ///
    /// let mut registry = DocumentRegistry::new();
    /// let id = registry.insert_or_update("a.rs".into(), 3, 10);
    ///
    /// let mut update = registry.get(id).unwrap().clone().into_update();
    /// update.token_length = 8;
    /// assert_eq!(registry.insert_or_update_record(update), id);
    /// assert_eq!(registry.get_by_path(Path::new("a.rs")).unwrap().token_length, 8);
    /// assert_eq!(registry.len(), 1);
    /// ```
    fn insert_or_update_record(&mut self, update: DocumentMetadataUpdate) -> DocId;

    /// Registers a document from its path and sizes alone.
    ///
    /// The file type is [`FileType::UnknownText`] whatever the extension, and fields, spans and
    /// features are empty. Quality signals come from the path and size only. On a known path, this
    /// discards any richer metadata stored earlier.
    ///
    /// ```
    /// use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
    /// use repo_reaper_types::FileType;
    ///
    /// let mut registry = DocumentRegistry::new();
    /// let id = registry.insert_or_update("tests/api.rs".into(), 12, 80);
    ///
    /// let metadata = registry.get(id).unwrap();
    /// assert_eq!(metadata.file_type, FileType::UnknownText);
    /// assert!(metadata.quality_signals.test);
    /// assert!(metadata.field_lengths.is_empty());
    /// ```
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

    /// Registers a document with per-field lengths but no spans or features.
    ///
    /// `token_length` is stored as given. It is not derived from `field_lengths`.
    ///
    /// ```
    /// use repo_reaper_documents::{DocumentCatalog, DocumentRegistry, StaticQualitySignals};
    /// use repo_reaper_types::{DocumentField, FileType};
    ///
    /// let mut registry = DocumentRegistry::new();
    /// let id = registry.insert_or_update_with_fields(
    ///     "src/lib.rs".into(),
    ///     12,
    ///     80,
    ///     FileType::Rust,
    ///     [(DocumentField::Content, 10), (DocumentField::Symbol, 2)].into(),
    ///     StaticQualitySignals::default(),
    /// );
    ///
    /// let metadata = registry.get(id).unwrap();
    /// assert_eq!(metadata.token_length, 12);
    /// assert_eq!(metadata.field_length(DocumentField::Symbol), 2);
    /// assert!(metadata.features.is_empty());
    /// ```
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

    /// Registers a complete record. By default this is the same as
    /// [`insert_or_update_record`](Self::insert_or_update_record).
    ///
    /// ```
    /// use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
    /// use repo_reaper_types::{DocumentFeature, DocumentField};
    ///
    /// let mut registry = DocumentRegistry::new();
    /// let id = registry.insert_or_update("a.rs".into(), 7, 30);
    ///
    /// let mut update = registry.get(id).unwrap().clone().into_update();
    /// update.features.push(DocumentFeature {
    ///     field: DocumentField::Symbol,
    ///     text: "score".to_owned(),
    ///     span: None,
    /// });
    /// registry.insert_or_update_with_features(update);
    /// assert_eq!(registry.get(id).unwrap().features[0].text, "score");
    /// ```
    fn insert_or_update_with_features(&mut self, update: DocumentMetadataUpdate) -> DocId {
        self.insert_or_update_record(update)
    }

    /// Removes the document at `path` and returns its record, or `None` if the path is unknown.
    ///
    /// Other documents keep their identifiers, but iteration order can change.
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
    ///
    /// let mut registry = DocumentRegistry::new();
    /// registry.insert_or_update("a.rs".into(), 3, 10);
    /// let kept = registry.insert_or_update("b.rs".into(), 5, 20);
    ///
    /// let removed = registry.remove(Path::new("a.rs")).unwrap();
    /// assert_eq!(removed.token_length, 3);
    /// assert_eq!(registry.doc_id(Path::new("b.rs")), Some(kept));
    /// assert_eq!(registry.total_token_length(), 5);
    /// assert!(registry.remove(Path::new("a.rs")).is_none());
    /// ```
    fn remove(&mut self, path: &Path) -> Option<DocumentMetadata>;
    /// Looks up a document by identifier. `None` if it was never assigned or has been removed.
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
    /// use repo_reaper_types::DocId;
    ///
    /// let mut registry = DocumentRegistry::new();
    /// let id = registry.insert_or_update("a.rs".into(), 3, 10);
    /// assert_eq!(registry.get(id).unwrap().path, Path::new("a.rs"));
    /// assert!(registry.get(DocId::from_u32(9)).is_none());
    /// ```
    fn get(&self, id: DocId) -> Option<&DocumentMetadata>;
    /// Visits every document once, in no guaranteed order.
    ///
    /// [`DocumentRegistry`] yields insertion order until a removal moves the last row into the gap.
    ///
    /// ```
    /// use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
    ///
    /// let mut registry = DocumentRegistry::new();
    /// registry.insert_or_update("b.rs".into(), 3, 10);
    /// registry.insert_or_update("a.rs".into(), 5, 20);
    ///
    /// let mut lengths: Vec<_> = registry.iter().map(|document| document.token_length).collect();
    /// lengths.sort_unstable();
    /// assert_eq!(lengths, [3, 5]);
    /// ```
    fn iter(&self) -> Box<dyn Iterator<Item = &DocumentMetadata> + '_>;
    /// Looks up a document by path. `None` if the path is unknown.
    ///
    /// Paths compare by component, without touching the filesystem, so `./a.rs` and `a.rs` differ.
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
    ///
    /// let mut registry = DocumentRegistry::new();
    /// registry.insert_or_update("src/a.rs".into(), 3, 10);
    /// assert_eq!(registry.get_by_path(Path::new("src//a.rs")).unwrap().token_length, 3);
    /// assert!(registry.get_by_path(Path::new("./src/a.rs")).is_none());
    /// ```
    fn get_by_path(&self, path: &Path) -> Option<&DocumentMetadata>;
    /// Returns the identifier assigned to `path`, or `None` if the path is unknown.
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
    ///
    /// let mut registry = DocumentRegistry::new();
    /// let id = registry.insert_or_update("a.rs".into(), 3, 10);
    /// assert_eq!(registry.doc_id(Path::new("a.rs")), Some(id));
    /// assert_eq!(registry.doc_id(Path::new("b.rs")), None);
    /// ```
    fn doc_id(&self, path: &Path) -> Option<DocId>;
    /// Counts the documents present now. Gaps left by removals do not count, so this is not a bound
    /// on identifiers.
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
    ///
    /// let mut registry = DocumentRegistry::new();
    /// registry.insert_or_update("a.rs".into(), 3, 10);
    /// let last = registry.insert_or_update("b.rs".into(), 5, 20);
    /// registry.remove(Path::new("a.rs"));
    /// assert_eq!(registry.len(), 1);
    /// assert_eq!(last.as_u32(), 1);
    /// ```
    fn len(&self) -> usize;
    /// Returns `true` when no documents are present, including after the last one is removed.
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
    ///
    /// let mut registry = DocumentRegistry::new();
    /// registry.insert_or_update("a.rs".into(), 3, 10);
    /// assert!(!registry.is_empty());
    /// registry.remove(Path::new("a.rs"));
    /// assert!(registry.is_empty());
    /// ```
    fn is_empty(&self) -> bool;
    /// Sums [`token_length`](DocumentMetadata::token_length) over the documents present now.
    ///
    /// ```
    /// use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
    ///
    /// let mut registry = DocumentRegistry::new();
    /// registry.insert_or_update("a.rs".into(), 3, 10);
    /// registry.insert_or_update("b.rs".into(), 5, 20);
    /// registry.insert_or_update("a.rs".into(), 4, 10);
    /// assert_eq!(registry.total_token_length(), 9);
    /// ```
    fn total_token_length(&self) -> u64;
    /// Returns the mean token length per document, or 0.0 for an empty catalog.
    ///
    /// ```
    /// use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
    ///
    /// let mut registry = DocumentRegistry::new();
    /// assert_eq!(registry.avg_doc_length(), 0.0);
    /// registry.insert_or_update("a.rs".into(), 3, 10);
    /// registry.insert_or_update("b.rs".into(), 6, 20);
    /// assert_eq!(registry.avg_doc_length(), 4.5);
    /// ```
    fn avg_doc_length(&self) -> f64;
    /// Returns the mean token length of `field` over all documents, or 0.0 for an empty catalog.
    ///
    /// Documents without the field count as length 0. [`DocumentRegistry`] scans every document on
    /// the first call after a change and answers from a cache until the next one.
    ///
    /// ```
    /// use repo_reaper_documents::{DocumentCatalog, DocumentRegistry, StaticQualitySignals};
    /// use repo_reaper_types::{DocumentField, FileType};
    ///
    /// let mut registry = DocumentRegistry::new();
    /// registry.insert_or_update_with_fields(
    ///     "a.rs".into(),
    ///     8,
    ///     40,
    ///     FileType::Rust,
    ///     [(DocumentField::Comment, 8)].into(),
    ///     StaticQualitySignals::default(),
    /// );
    /// registry.insert_or_update("b.rs".into(), 5, 20);
    /// assert_eq!(registry.avg_field_length(DocumentField::Comment), 4.0);
    /// ```
    fn avg_field_length(&self, field: DocumentField) -> f64;
}

impl DocumentRegistry {
    /// Creates an empty registry. The first document inserted gets identifier 0.
    ///
    /// ```
    /// use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
    ///
    /// let mut registry = DocumentRegistry::new();
    /// assert!(registry.is_empty());
    /// assert_eq!(registry.insert_or_update("a.rs".into(), 3, 10).as_u32(), 0);
    /// ```
    pub fn new() -> Self {
        Self::default()
    }

    /// Rebuild derived maps without changing identifiers after deletions.
    /// The input can be in any order but paths and IDs must each be unique.
    ///
    /// Returns `None` for a duplicate path or ID, an ID of `u32::MAX`, or a token total that
    /// overflows `u64`. The next insertion gets the highest ID present plus one, so an ID above
    /// that which was freed before the rebuild can be assigned again.
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
    ///
    /// let mut registry = DocumentRegistry::new();
    /// registry.insert_or_update("a.rs".into(), 3, 10);
    /// let kept = registry.insert_or_update("b.rs".into(), 5, 20);
    /// registry.remove(Path::new("a.rs"));
    ///
    /// let records: Vec<_> = registry.iter().cloned().collect();
    /// let mut rebuilt = DocumentRegistry::from_records(records.clone()).unwrap();
    /// assert_eq!(rebuilt.doc_id(Path::new("b.rs")), Some(kept));
    /// assert_eq!(rebuilt.insert_or_update("c.rs".into(), 1, 4).as_u32(), 2);
    ///
    /// let duplicated = [records.clone(), records].concat();
    /// assert!(DocumentRegistry::from_records(duplicated).is_none());
    /// ```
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

    /// Visits every document with its identifier, in the same order as [`DocumentCatalog::iter`].
    ///
    /// ```
    /// use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
    ///
    /// let mut registry = DocumentRegistry::new();
    /// registry.insert_or_update("a.rs".into(), 3, 10);
    /// registry.insert_or_update("b.rs".into(), 5, 20);
    ///
    /// let lengths: Vec<_> =
    ///     registry.documents_iter().map(|(id, document)| (id.as_u32(), document.token_length)).collect();
    /// assert_eq!(lengths, [(0, 3), (1, 5)]);
    /// ```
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
