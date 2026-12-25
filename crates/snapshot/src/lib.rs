//! Versioned JSON snapshots of a complete index.
//!
//! [`write_snapshot`] saves an index to one file, and [`load_snapshot`] rebuilds it
//! without reading the source tree. Loading fails if the snapshot was written with
//! another schema version, analyzer configuration or source root. It doesn't check
//! whether source files have changed since the snapshot was written.
//!
//! ```
//! use std::path::Path;
//!
//! use repo_reaper_snapshot::{load_snapshot, write_snapshot};
//! # use std::{collections::HashSet, fs};
//! # use repo_reaper_index::InvertedIndex;
//! # use repo_reaper_tokenizer::{Config, n_gram_transform};
//! # use rust_stemmers::{Algorithm, Stemmer};
//! # let config = Config {
//! #     n_grams: 1,
//! #     stemmer: Stemmer::create(Algorithm::English),
//! #     stop_words: HashSet::new(),
//! # };
//! # let source = tempfile::tempdir()?;
//! # let cache = tempfile::tempdir()?;
//!
//! fs::write(source.path().join("a.rs"), "ranked search")?;
//! let index = InvertedIndex::new(
//!     source.path(),
//!     |text| n_gram_transform(text, &config),
//!     Some(source.path()),
//! );
//!
//! write_snapshot(&index, cache.path(), source.path(), &config)?;
//! let loaded = load_snapshot(cache.path(), source.path(), &config)?;
//!
//! assert_eq!(loaded.num_docs(), 1);
//! assert_eq!(loaded.doc_id(Path::new("a.rs")), index.doc_id(Path::new("a.rs")));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::{
    collections::{HashMap, hash_map::DefaultHasher},
    fs,
    hash::{Hash, Hasher},
    io,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use repo_reaper_documents::{DocumentCatalog, DocumentMetadata, DocumentRegistry};
use repo_reaper_index::{CorpusStats, InvertedIndex};
use repo_reaper_postings::TermDocument;
use repo_reaper_tokenizer::Config;
use repo_reaper_types::{DocId, Term};

/// Version of the file layout and analyzers. A snapshot with any other version is
/// rejected, and the value also feeds [`config_hash`].
pub const SNAPSHOT_SCHEMA_VERSION: u32 = 14;
const SNAPSHOT_FILE: &str = "snapshot.json";

/// Describes a snapshot: what it was built from, and when.
///
/// [`write_snapshot`] returns this and stores it in the file.
/// [`load_snapshot`] checks the schema version, configuration hash and source root.
///
/// ```
/// use repo_reaper_snapshot::{SNAPSHOT_SCHEMA_VERSION, config_hash, write_snapshot};
/// # use std::{collections::HashSet, fs};
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_tokenizer::{Config, n_gram_transform};
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: HashSet::new(),
/// # };
/// # let source = tempfile::tempdir()?;
/// # let cache = tempfile::tempdir()?;
///
/// fs::write(source.path().join("a.rs"), "ranked search")?;
/// let index = InvertedIndex::new(
///     source.path(),
///     |text| n_gram_transform(text, &config),
///     Some(source.path()),
/// );
///
/// let metadata = write_snapshot(&index, cache.path(), source.path(), &config)?;
///
/// assert_eq!(metadata.schema_version, SNAPSHOT_SCHEMA_VERSION);
/// assert_eq!(metadata.config_hash, config_hash(&config));
/// assert_eq!(metadata.source_root, source.path());
/// assert_eq!(metadata.corpus_stats.document_count, 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SnapshotMetadata {
    /// [`SNAPSHOT_SCHEMA_VERSION`] at the time of writing.
    pub schema_version: u32,
    /// [`config_hash`] of the configuration passed to [`write_snapshot`].
    pub config_hash: u64,
    /// Source root exactly as the caller passed it, without canonicalization.
    pub source_root: PathBuf,
    /// Index statistics, with at most 10 high-frequency terms.
    pub corpus_stats: CorpusStats,
    /// Write time in whole seconds since the Unix epoch, or 0 if the clock is before it.
    pub created_unix_secs: u64,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct IndexSnapshot {
    metadata: SnapshotMetadata,
    documents: Vec<DocumentMetadata>,
    postings: Vec<TermSnapshot>,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct TermSnapshot {
    term: String,
    documents: Vec<TermDocumentSnapshot>,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct TermDocumentSnapshot {
    doc_id: u32,
    term_document: TermDocument,
}

/// Reasons a snapshot can't be written or loaded.
///
/// [`Schema`](Self::Schema), [`ConfigHash`](Self::ConfigHash) and
/// [`SourceRoot`](Self::SourceRoot) mean the file is readable but doesn't match the
/// caller, so the index must be rebuilt.
///
/// ```
/// use repo_reaper_snapshot::{SnapshotError, load_snapshot, write_snapshot};
/// # use std::{collections::HashSet, fs};
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_tokenizer::{Config, n_gram_transform};
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: HashSet::new(),
/// # };
/// # let source = tempfile::tempdir()?;
/// # let cache = tempfile::tempdir()?;
///
/// let index = InvertedIndex::new_fielded(source.path(), &config, None);
/// write_snapshot(&index, cache.path(), source.path(), &config)?;
///
/// let bigrams = Config { n_grams: 2, ..config };
/// let error = load_snapshot(cache.path(), source.path(), &bigrams).unwrap_err();
/// assert!(matches!(error, SnapshotError::ConfigHash { .. }));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, thiserror::Error)]
pub enum SnapshotError {
    /// Document or term records are duplicated, a term has no documents, a term's
    /// document IDs aren't strictly increasing, or a posting names an unknown document.
    #[error("snapshot has inconsistent or duplicate document or term records")]
    Inconsistent,
    /// The snapshot file can't be read or written, or its directory can't be created.
    /// A missing snapshot is reported here with [`io::ErrorKind::NotFound`].
    #[error("snapshot io failed for {path}: {source}")]
    Io {
        /// File or directory the operation failed on.
        path: PathBuf,
        /// Underlying filesystem error.
        #[source]
        source: io::Error,
    },
    /// The index can't be serialized, or the file isn't JSON of the current layout.
    /// A file from another schema version gives this error if its layout differs.
    #[error("snapshot serialization failed for {path}: {source}")]
    Json {
        /// Snapshot file being read or written.
        path: PathBuf,
        /// Underlying JSON error.
        #[source]
        source: serde_json::Error,
    },
    /// The file parses, but its version isn't [`SNAPSHOT_SCHEMA_VERSION`].
    #[error("snapshot schema version {found} is incompatible with {expected}")]
    Schema {
        /// Version stored in the file.
        found: u32,
        /// Version this build supports.
        expected: u32,
    },
    /// The snapshot was written with a different [`config_hash`].
    #[error("snapshot config hash {found} does not match current config hash {expected}")]
    ConfigHash {
        /// Hash stored in the file.
        found: u64,
        /// Hash of the configuration passed by the caller.
        expected: u64,
    },
    /// The snapshot was written for a different source root.
    #[error("snapshot source root {found} does not match current source root {expected}")]
    SourceRoot {
        /// Root stored in the file.
        found: PathBuf,
        /// Root passed by the caller.
        expected: PathBuf,
    },
}

/// Returns the path of the snapshot file in `index_dir`, without touching the filesystem.
///
/// ```
/// use std::path::Path;
///
/// use repo_reaper_snapshot::snapshot_path;
///
/// assert_eq!(snapshot_path(Path::new("cache")), Path::new("cache/snapshot.json"));
/// ```
pub fn snapshot_path(index_dir: &Path) -> PathBuf {
    index_dir.join(SNAPSHOT_FILE)
}

/// Words that identify a stemmer by its output, since [`Config::stemmer`] doesn't
/// expose its algorithm. There is one inflected word per supported language, and
/// every two algorithms stem at least one of them differently.
const STEMMER_PROBES: [&str; 18] = [
    "والكتابات",
    "husene",
    "mogelijkheden",
    "running",
    "taloissa",
    "nationalité",
    "häuser",
    "ανθρώπους",
    "házakban",
    "velocemente",
    "husenes",
    "informações",
    "copiilor",
    "книгами",
    "corriendo",
    "flickorna",
    "புத்தகங்கள்",
    "kitaplardan",
];

/// Hashes the settings that decide whether a saved index can be reused.
///
/// The hash covers the n-gram size, the stemming algorithm, the stop words in any
/// order, [`SNAPSHOT_SCHEMA_VERSION`] and whether the syntax parser is compiled in.
/// The value may change between Rust releases.
///
/// ```
/// use std::collections::HashSet;
///
/// use repo_reaper_snapshot::config_hash;
/// use repo_reaper_tokenizer::Config;
/// use rust_stemmers::{Algorithm, Stemmer};
///
/// let config = |n_grams, algorithm, stop_words: [&str; 2]| Config {
///     n_grams,
///     stemmer: Stemmer::create(algorithm),
///     stop_words: HashSet::from(stop_words.map(String::from)),
/// };
///
/// let hash = config_hash(&config(1, Algorithm::English, ["the", "a"]));
/// assert_eq!(hash, config_hash(&config(1, Algorithm::English, ["a", "the"])));
/// assert_ne!(hash, config_hash(&config(2, Algorithm::English, ["the", "a"])));
/// assert_ne!(hash, config_hash(&config(1, Algorithm::French, ["the", "a"])));
/// ```
pub fn config_hash(config: &Config) -> u64 {
    let mut hasher = DefaultHasher::new();
    // The block cache and JSON snapshot must both reject obsolete analyzers.
    SNAPSHOT_SCHEMA_VERSION.hash(&mut hasher);
    repo_reaper_index::HAS_SYNTAX_PARSER.hash(&mut hasher);
    config.n_grams.hash(&mut hasher);
    for word in STEMMER_PROBES {
        config.stemmer.stem(word).hash(&mut hasher);
    }
    let mut stop_words = config.stop_words.iter().collect::<Vec<_>>();
    stop_words.sort();
    for word in stop_words {
        word.hash(&mut hasher);
    }
    hasher.finish()
}

/// Writes `index` to [`snapshot_path`] and returns the metadata stored with it.
///
/// Creates `index_dir` if needed and replaces any existing snapshot. The write isn't
/// atomic, so an interrupted call can leave a file that won't load.
///
/// `source_root` and `config` are recorded, not checked against `index`. Pass the
/// values the index was built with, since [`load_snapshot`] must be given the same ones.
///
/// # Errors
///
/// Returns [`SnapshotError::Io`] if the directory or file can't be written, and
/// [`SnapshotError::Json`] if the index can't be serialized.
///
/// ```
/// use repo_reaper_snapshot::{snapshot_path, write_snapshot};
/// # use std::{collections::HashSet, fs};
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_tokenizer::{Config, n_gram_transform};
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: HashSet::new(),
/// # };
/// # let source = tempfile::tempdir()?;
/// # let cache = tempfile::tempdir()?;
///
/// fs::write(source.path().join("a.rs"), "ranked search")?;
/// let index = InvertedIndex::new(
///     source.path(),
///     |text| n_gram_transform(text, &config),
///     Some(source.path()),
/// );
///
/// let index_dir = cache.path().join("new");
/// let metadata = write_snapshot(&index, &index_dir, source.path(), &config)?;
///
/// assert!(snapshot_path(&index_dir).is_file());
/// assert_eq!(metadata.corpus_stats, index.corpus_stats(10));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.snapshot.write", level = "info", skip_all, fields(documents = index.num_docs())))]
pub fn write_snapshot(
    index: &InvertedIndex,
    index_dir: &Path,
    source_root: &Path,
    config: &Config,
) -> Result<SnapshotMetadata, SnapshotError> {
    fs::create_dir_all(index_dir).map_err(|source| SnapshotError::Io {
        path: index_dir.to_path_buf(),
        source,
    })?;

    let metadata = SnapshotMetadata {
        schema_version: SNAPSHOT_SCHEMA_VERSION,
        config_hash: config_hash(config),
        source_root: source_root.to_path_buf(),
        corpus_stats: index.corpus_stats(10),
        created_unix_secs: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_secs()),
    };
    let snapshot = IndexSnapshot::from_index(index, metadata.clone());
    let path = snapshot_path(index_dir);
    let json = serde_json::to_vec(&snapshot).map_err(|source| SnapshotError::Json {
        path: path.clone(),
        source,
    })?;
    fs::write(&path, json).map_err(|source| SnapshotError::Io {
        path: path.clone(),
        source,
    })?;
    Ok(metadata)
}

/// Reads the snapshot in `index_dir` and rebuilds the index, keeping its document IDs.
///
/// `source_root` must equal the path given to [`write_snapshot`]. Paths are compared
/// as written, so a relative and an absolute path to one directory don't match.
/// The whole file is read and parsed before anything is checked.
///
/// # Errors
///
/// Returns [`SnapshotError::Io`] if the file can't be read and [`SnapshotError::Json`]
/// if it can't be parsed. It then checks the schema version, configuration hash and
/// source root in that order and returns the first mismatch. Contradictory records
/// give [`SnapshotError::Inconsistent`].
///
/// ```
/// use repo_reaper_snapshot::{SnapshotError, load_snapshot, write_snapshot};
/// # use std::{collections::HashSet, fs};
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_tokenizer::{Config, n_gram_transform};
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: HashSet::new(),
/// # };
/// # let source = tempfile::tempdir()?;
/// # let cache = tempfile::tempdir()?;
///
/// fs::write(source.path().join("a.rs"), "ranked search")?;
/// let index = InvertedIndex::new(
///     source.path(),
///     |text| n_gram_transform(text, &config),
///     Some(source.path()),
/// );
/// write_snapshot(&index, cache.path(), source.path(), &config)?;
///
/// let loaded = load_snapshot(cache.path(), source.path(), &config)?;
/// assert_eq!(loaded.corpus_stats(10), index.corpus_stats(10));
///
/// let other_root = load_snapshot(cache.path(), cache.path(), &config);
/// assert!(matches!(other_root, Err(SnapshotError::SourceRoot { .. })));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(name = "rr.snapshot.load", level = "info", skip_all)
)]
pub fn load_snapshot(
    index_dir: &Path,
    source_root: &Path,
    config: &Config,
) -> Result<InvertedIndex, SnapshotError> {
    let path = snapshot_path(index_dir);
    let json = fs::read(&path).map_err(|source| SnapshotError::Io {
        path: path.clone(),
        source,
    })?;
    let snapshot: IndexSnapshot =
        serde_json::from_slice(&json).map_err(|source| SnapshotError::Json {
            path: path.clone(),
            source,
        })?;
    snapshot.validate(source_root, config)?;
    snapshot.into_index()
}

impl IndexSnapshot {
    fn from_index(index: &InvertedIndex, metadata: SnapshotMetadata) -> Self {
        let mut documents = index
            .documents_iter()
            .map(|(_, metadata)| metadata.clone())
            .collect::<Vec<_>>();
        documents.sort_by_key(|metadata| metadata.id);

        let mut postings = index
            .postings_iter()
            .map(|(term, documents)| TermSnapshot {
                term: term.0.clone(),
                documents: documents
                    .into_iter()
                    .map(|(doc_id, term_document)| TermDocumentSnapshot {
                        doc_id: doc_id.as_u32(),
                        term_document: term_document.clone(),
                    })
                    .collect(),
            })
            .collect::<Vec<_>>();
        postings.sort_unstable_by(|a, b| a.term.cmp(&b.term));

        Self {
            metadata,
            documents,
            postings,
        }
    }

    fn validate(&self, source_root: &Path, config: &Config) -> Result<(), SnapshotError> {
        if self.metadata.schema_version != SNAPSHOT_SCHEMA_VERSION {
            return Err(SnapshotError::Schema {
                found: self.metadata.schema_version,
                expected: SNAPSHOT_SCHEMA_VERSION,
            });
        }

        let expected_config_hash = config_hash(config);
        if self.metadata.config_hash != expected_config_hash {
            return Err(SnapshotError::ConfigHash {
                found: self.metadata.config_hash,
                expected: expected_config_hash,
            });
        }

        if self.metadata.source_root != source_root {
            return Err(SnapshotError::SourceRoot {
                found: self.metadata.source_root.clone(),
                expected: source_root.to_path_buf(),
            });
        }

        Ok(())
    }

    fn into_index(self) -> Result<InvertedIndex, SnapshotError> {
        let registry =
            DocumentRegistry::from_records(self.documents).ok_or(SnapshotError::Inconsistent)?;
        let mut postings = HashMap::with_capacity(self.postings.len());
        for term in self.postings {
            let mut list = repo_reaper_postings::OwnedPostingList::default();
            let mut previous = None;
            for row in term.documents {
                let id = DocId::from_u32(row.doc_id);
                if registry.get(id).is_none() || previous.is_some_and(|prev| prev >= id) {
                    return Err(SnapshotError::Inconsistent);
                }
                previous = Some(id);
                list.insert(id, row.term_document);
            }
            if list.is_empty() || postings.insert(Term(term.term), list).is_some() {
                return Err(SnapshotError::Inconsistent);
            }
        }
        Ok(InvertedIndex::from_parts(postings, registry))
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::HashSet, fs, path::Path};

    use repo_reaper_index::InvertedIndex;
    use repo_reaper_tokenizer::{Config, n_gram_transform};
    use repo_reaper_types::DocumentField;
    use rust_stemmers::{Algorithm, Stemmer};

    use super::{SnapshotError, config_hash, load_snapshot, snapshot_path, write_snapshot};

    fn config() -> Config {
        Config {
            n_grams: 1,
            stemmer: Stemmer::create(Algorithm::English),
            stop_words: HashSet::new(),
        }
    }

    #[test]
    fn snapshot_round_trips_exportable_code_features() {
        let source = tempfile::tempdir().unwrap();
        let index_dir = tempfile::tempdir().unwrap();
        fs::write(
            source.path().join("a.rs"),
            r#"
use std::collections::HashMap;

pub fn bm25_score() {
    let label = "BM25 score";
}
"#,
        )
        .unwrap();
        let config = config();
        let index = InvertedIndex::new_fielded(source.path(), &config, Some(source.path()));
        let doc_id = index.doc_id(Path::new("a.rs")).unwrap();
        let original = index.document(doc_id).unwrap();
        let (field, text) = if repo_reaper_index::HAS_SYNTAX_PARSER {
            (DocumentField::Symbol, "bm25_score")
        } else {
            (DocumentField::StringLiteral, "BM25 score")
        };
        assert!(
            original
                .features
                .iter()
                .any(|feature| feature.field == field && feature.text == text)
        );

        write_snapshot(&index, index_dir.path(), source.path(), &config).unwrap();

        let loaded = load_snapshot(index_dir.path(), source.path(), &config).unwrap();
        let loaded_doc_id = loaded.doc_id(Path::new("a.rs")).unwrap();
        let loaded_metadata = loaded.document(loaded_doc_id).unwrap();

        assert_eq!(loaded_metadata.features, original.features);
    }

    #[test]
    fn snapshot_preserves_sparse_ids_and_rejects_orphan_postings() {
        use repo_reaper_types::Term;
        let source = tempfile::tempdir().unwrap();
        let cache = tempfile::tempdir().unwrap();
        let config = config();
        let mut index = InvertedIndex::from_documents(&[
            ("first", &[("a", 1)]),
            ("gone", &[("gone", 2)]),
            ("last", &[("c", 3)]),
        ]);
        index.remove_document(Path::new("gone"));
        let id = index.doc_id(Path::new("last")).unwrap();
        write_snapshot(&index, cache.path(), source.path(), &config).unwrap();
        let mut loaded = load_snapshot(cache.path(), source.path(), &config).unwrap();
        assert_eq!(loaded.doc_id(Path::new("last")), Some(id));
        assert!(
            loaded
                .get_postings(&Term("c".into()))
                .unwrap()
                .contains_key(&id)
        );
        let added = source.path().join("new");
        fs::write(&added, "new event").unwrap();
        loaded.update(&added, &|s| n_gram_transform(s, &config));
        assert!(loaded.doc_id(&added).unwrap() > id);
        assert_eq!(loaded.document(id).unwrap().path, Path::new("last"));

        let file = snapshot_path(cache.path());
        let mut snapshot: super::IndexSnapshot =
            serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
        snapshot.postings[0].documents[0].doc_id = 1;
        fs::write(&file, serde_json::to_vec(&snapshot).unwrap()).unwrap();
        assert!(matches!(
            load_snapshot(cache.path(), source.path(), &config),
            Err(SnapshotError::Inconsistent)
        ));
    }

    #[test]
    fn snapshot_rejects_invalid_metadata() {
        let source = tempfile::tempdir().unwrap();
        let index_dir = tempfile::tempdir().unwrap();
        fs::write(source.path().join("a.rs"), "rust").unwrap();
        let config = config();
        let index = InvertedIndex::new(
            source.path(),
            |content| n_gram_transform(content, &config),
            Some(source.path()),
        );
        write_snapshot(&index, index_dir.path(), source.path(), &config).unwrap();

        let mut json = fs::read_to_string(snapshot_path(index_dir.path())).unwrap();
        json = json.replace(
            &format!("\"schema_version\":{}", super::SNAPSHOT_SCHEMA_VERSION),
            "\"schema_version\":99",
        );
        fs::write(snapshot_path(index_dir.path()), json).unwrap();

        assert!(matches!(
            load_snapshot(index_dir.path(), source.path(), &config).unwrap_err(),
            SnapshotError::Schema { .. }
        ));
    }

    #[test]
    fn config_hash_tells_every_stemmer_apart() {
        // No wildcard arm, so a new algorithm must be added to `ALGORITHMS`.
        fn position(algorithm: Algorithm) -> usize {
            match algorithm {
                Algorithm::Arabic => 0,
                Algorithm::Danish => 1,
                Algorithm::Dutch => 2,
                Algorithm::English => 3,
                Algorithm::Finnish => 4,
                Algorithm::French => 5,
                Algorithm::German => 6,
                Algorithm::Greek => 7,
                Algorithm::Hungarian => 8,
                Algorithm::Italian => 9,
                Algorithm::Norwegian => 10,
                Algorithm::Portuguese => 11,
                Algorithm::Romanian => 12,
                Algorithm::Russian => 13,
                Algorithm::Spanish => 14,
                Algorithm::Swedish => 15,
                Algorithm::Tamil => 16,
                Algorithm::Turkish => 17,
            }
        }
        const ALGORITHMS: [Algorithm; 18] = [
            Algorithm::Arabic,
            Algorithm::Danish,
            Algorithm::Dutch,
            Algorithm::English,
            Algorithm::Finnish,
            Algorithm::French,
            Algorithm::German,
            Algorithm::Greek,
            Algorithm::Hungarian,
            Algorithm::Italian,
            Algorithm::Norwegian,
            Algorithm::Portuguese,
            Algorithm::Romanian,
            Algorithm::Russian,
            Algorithm::Spanish,
            Algorithm::Swedish,
            Algorithm::Tamil,
            Algorithm::Turkish,
        ];
        let hash = |algorithm| {
            config_hash(&Config {
                stemmer: Stemmer::create(algorithm),
                ..config()
            })
        };

        for (i, a) in ALGORITHMS.into_iter().enumerate() {
            assert_eq!(position(a), i);
            assert_eq!(hash(a), hash(a), "{a:?}");
            for b in &ALGORITHMS[..i] {
                assert_ne!(hash(a), hash(*b), "{a:?} and {b:?}");
            }
        }
    }
}
