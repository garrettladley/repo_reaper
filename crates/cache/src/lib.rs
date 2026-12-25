//! Incremental ranked snapshots. Validate the exact source bytes the index
//! sees, independently of file timestamps or a running filesystem watcher.
//!
//! [`prepare`] reads the source tree and reuses, updates or rebuilds the
//! snapshot. [`open_frozen`] reads the last snapshot without that walk. Both
//! return a [`Loaded`] index, and can limit it to the terms a query needs.
//!
//! ```
//! use std::{collections::HashSet, fs, path::Path};
//!
//! use repo_reaper_cache::{Layout, Status, prepare};
//! use repo_reaper_reader::IndexMode;
//! use repo_reaper_tokenizer::Config;
//! use rust_stemmers::{Algorithm, Stemmer};
//!
//! let dir = tempfile::tempdir()?;
//! let root = dir.path();
//! let cache = root.join(".rr");
//! let config = Config {
//!     n_grams: 1,
//!     stemmer: Stemmer::create(Algorithm::English),
//!     stop_words: HashSet::new(),
//! };
//! let layout = Layout { mode: IndexMode::Ranked, respect_gitignore: true };
//! let load = || prepare(root, Some(&cache), &config, layout, false, None);
//!
//! fs::write(root.join("a.rs"), "fn parse() {}")?;
//! assert_eq!(load()?.status, Status::Built);
//! assert_eq!(load()?.status, Status::Reused);
//!
//! fs::write(root.join("b.rs"), "fn render() {}")?;
//! let loaded = load()?;
//! assert_eq!(loaded.status, Status::Updated { changed: 1, removed: 0 });
//! assert!(loaded.index.doc_id(Path::new("b.rs")).is_some());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod format;

use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    fs, io,
    path::{Path, PathBuf},
    sync::Mutex,
};

use repo_reaper_corpus::{
    FileSystemIndexCorpus, IndexBuildReport, IndexCorpus, IndexCorpusDocument, IndexCorpusScan,
};
use repo_reaper_index::InvertedIndex;
use repo_reaper_reader::IndexMode;
use repo_reaper_snapshot::config_hash;
use repo_reaper_tokenizer::Config;
use repo_reaper_types::{DocId, Term};
use serde::{Deserialize, Serialize};

const MAX_CHANGED_FILES: usize = 256;

type Fingerprints = HashMap<PathBuf, [u8; 32]>;
type FrozenHashes = Vec<(DocId, [u8; 32])>;

/// Why a snapshot could not be loaded, refreshed or written.
///
/// [`prepare`] rebuilds on an unreadable or incompatible snapshot, so it only
/// reports problems with the source root, the directory or the write.
/// [`open_frozen`] has no fallback and reports them all.
///
/// ```
/// # use std::collections::HashSet;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # use repo_reaper_tokenizer::Config;
/// # use repo_reaper_reader::IndexMode;
/// use repo_reaper_cache::{CacheError, Layout, prepare};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: HashSet::new(),
/// # };
/// # let dir = tempfile::tempdir()?;
/// # let root = dir.path();
/// # let layout = Layout { mode: IndexMode::Lexical, respect_gitignore: true };
///
/// let result = prepare(root, Some(root), &config, layout, false, None);
/// assert!(matches!(result, Err(CacheError::SameDirectory)));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, thiserror::Error)]
pub enum CacheError {
    /// A filesystem operation failed. A missing snapshot is `NotFound`.
    #[error("could not access the search cache: {0}")]
    Io(#[from] io::Error),
    /// A record does not match the snapshot format.
    #[error("could not encode or decode a search cache record: {0}")]
    Codec(#[from] postcard::Error),
    /// The magic bytes, a checksum or a structural check failed.
    #[error("the search cache is incomplete or inconsistent")]
    Invalid,
    /// The source root, [`Layout`], tokenizer settings or parser support differ.
    #[error("the search cache was built with a different configuration")]
    Incompatible,
    /// The snapshot directory is the source root. A subdirectory is allowed.
    #[error("the index directory must be separate from the search root")]
    SameDirectory,
    /// The text does not match the frozen snapshot, or its path is not in it.
    #[error("source differs from the frozen index, rebuild with --reindex")]
    SourceChanged,
}

/// Which files a snapshot covers and how they are analyzed.
///
/// A snapshot is only reused under the layout that built it.
///
/// ```
/// # use std::collections::HashSet;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # use repo_reaper_tokenizer::Config;
/// use repo_reaper_cache::{Layout, Status, prepare};
/// use repo_reaper_reader::IndexMode;
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: HashSet::new(),
/// # };
/// # let dir = tempfile::tempdir()?;
/// # let root = dir.path();
/// # let cache = root.join(".rr");
/// let lexical = Layout { mode: IndexMode::Lexical, respect_gitignore: true };
/// let plain = Layout { mode: IndexMode::Plain, ..lexical };
/// let load = |layout| prepare(root, Some(&cache), &config, layout, false, None);
///
/// assert_eq!(load(lexical)?.status, Status::Built);
/// assert_eq!(load(lexical)?.status, Status::Reused);
/// assert_eq!(load(plain)?.status, Status::Built);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Layout {
    /// How each document is analyzed.
    pub mode: IndexMode,
    /// Whether to skip files excluded by ignore rules.
    pub respect_gitignore: bool,
}

#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
struct Key {
    root: PathBuf,
    layout: Layout,
    tokenizer: u64,
    syntax: bool,
}

impl Key {
    fn new(root: PathBuf, config: &Config, layout: Layout) -> Self {
        Self {
            root,
            layout,
            tokenizer: config_hash(config),
            syntax: matches!(layout.mode, IndexMode::Fielded | IndexMode::Ranked)
                && repo_reaper_index::HAS_SYNTAX_PARSER,
        }
    }
}

/// How a load or refresh produced its index.
///
/// `changed` counts new and modified files, `removed` counts indexed paths that
/// are gone, newly ignored or no longer readable as text. A rename adds one to each.
///
/// ```
/// # use std::collections::HashSet;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # use repo_reaper_tokenizer::Config;
/// # use std::fs;
/// # use repo_reaper_reader::IndexMode;
/// use repo_reaper_cache::{Layout, Status, prepare};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: HashSet::new(),
/// # };
/// # let dir = tempfile::tempdir()?;
/// # let root = dir.path();
/// # let cache = root.join(".rr");
/// # let layout = Layout { mode: IndexMode::Lexical, respect_gitignore: true };
/// fs::write(root.join("old.txt"), "alpha")?;
/// let load = || prepare(root, Some(&cache), &config, layout, false, None);
/// assert_eq!(load()?.status, Status::Built);
///
/// fs::rename(root.join("old.txt"), root.join("new.txt"))?;
/// assert_eq!(load()?.status, Status::Updated { changed: 1, removed: 1 });
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Status {
    /// Every visible file was analyzed.
    Built,
    /// The source matches the snapshot. Nothing was analyzed or written.
    Reused,
    /// No source walk. Results describe the last persisted snapshot.
    Frozen,
    /// Only the differences were analyzed, and the snapshot, if any, was
    /// rewritten.
    Updated {
        /// Files added or modified.
        changed: usize,
        /// Indexed paths no longer present.
        removed: usize,
    },
    /// Changes applied to this projection only. The on-disk base is unchanged.
    Overlay {
        /// Files added or modified.
        changed: usize,
        /// Indexed paths no longer present.
        removed: usize,
    },
}

/// An index together with how it was obtained and what can still be done to it.
///
/// ```
/// # use std::collections::HashSet;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # use repo_reaper_tokenizer::Config;
/// # use std::fs;
/// # use repo_reaper_reader::IndexMode;
/// use repo_reaper_cache::{Layout, Status, prepare};
/// use repo_reaper_types::Term;
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: HashSet::new(),
/// # };
/// # let dir = tempfile::tempdir()?;
/// # let root = dir.path();
/// # let cache = root.join(".rr");
/// # let layout = Layout { mode: IndexMode::Lexical, respect_gitignore: true };
/// fs::write(root.join("a.txt"), "alpha beta")?;
/// prepare(root, Some(&cache), &config, layout, false, None)?;
///
/// let alpha = Term("alpha".into());
/// let terms = HashSet::from([&alpha]);
/// let loaded = prepare(root, Some(&cache), &config, layout, false, Some(&terms))?;
/// assert_eq!(loaded.status, Status::Reused);
/// assert_eq!(loaded.index.doc_freq(&alpha), 1);
/// assert_eq!(loaded.index.doc_freq(&Term("beta".into())), 0); // not loaded
/// assert!(loaded.tracker.is_none());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct Loaded {
    /// The cache retains field statistics and positions, omitting captured
    /// source fragments and syntax spans. If a term projection was requested,
    /// this index covers the requested terms and any later calls to include.
    /// Feedback and cosine norms require a complete load.
    pub index: InvertedIndex,
    /// How `index` was produced.
    pub status: Status,
    /// Refreshes `index` after edits. `None` for frozen and uncached loads, and
    /// whenever terms were selected.
    pub tracker: Option<Tracker>,
    projection: Option<format::Projection>,
    frozen: Option<FrozenHashes>,
}

impl Loaded {
    /// Wraps an index that has no snapshot behind it.
    ///
    /// The status is [`Status::Built`], there is no tracker, and
    /// [`include`](Self::include) and [`verify_source`](Self::verify_source)
    /// succeed without doing anything.
    ///
    /// ```
    /// # use std::collections::HashSet;
    /// # use rust_stemmers::{Algorithm, Stemmer};
    /// # use repo_reaper_tokenizer::Config;
    /// # use std::fs;
    /// use repo_reaper_cache::{Loaded, Status};
    /// use repo_reaper_index::InvertedIndex;
    /// # let config = Config {
    /// #     n_grams: 1,
    /// #     stemmer: Stemmer::create(Algorithm::English),
    /// #     stop_words: HashSet::new(),
    /// # };
    /// # let dir = tempfile::tempdir()?;
    /// # let root = dir.path();
    /// fs::write(root.join("a.txt"), "alpha")?;
    /// let loaded = Loaded::uncached(InvertedIndex::new_fielded(root, &config, Some(root)));
    /// assert_eq!(loaded.status, Status::Built);
    /// assert_eq!(loaded.index.num_docs(), 1);
    /// assert!(loaded.tracker.is_none());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn uncached(index: InvertedIndex) -> Self {
        Self {
            index,
            status: Status::Built,
            tracker: None,
            projection: None,
            frozen: None,
        }
    }

    /// Extend the projection from its original open snapshot. No filesystem
    /// walk is performed. Call only while the source and catalog are fixed.
    ///
    /// Terms already loaded or with no postings are skipped, and a complete
    /// load is left as it is. On an error, terms before the failing
    /// one stay loaded.
    ///
    /// ```
    /// # use std::collections::HashSet;
    /// # use rust_stemmers::{Algorithm, Stemmer};
    /// # use repo_reaper_tokenizer::Config;
    /// # use std::fs;
    /// # use repo_reaper_reader::IndexMode;
    /// use repo_reaper_cache::{Layout, open_frozen, prepare};
    /// use repo_reaper_types::Term;
    /// # let config = Config {
    /// #     n_grams: 1,
    /// #     stemmer: Stemmer::create(Algorithm::English),
    /// #     stop_words: HashSet::new(),
    /// # };
    /// # let dir = tempfile::tempdir()?;
    /// # let root = dir.path();
    /// # let cache = root.join(".rr");
    /// # let layout = Layout { mode: IndexMode::Lexical, respect_gitignore: true };
    /// fs::write(root.join("a.txt"), "alpha beta")?;
    /// prepare(root, Some(&cache), &config, layout, false, None)?;
    ///
    /// let mut loaded = open_frozen(root, &cache, &config, layout, Some(&HashSet::new()))?;
    /// assert_eq!(loaded.index.vocabulary_size(), 0);
    ///
    /// let beta = Term("beta".into());
    /// loaded.include([&beta].into_iter())?;
    /// assert_eq!(loaded.index.vocabulary_size(), 1);
    /// assert_eq!(loaded.index.doc_freq(&beta), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn include<'a>(&mut self, terms: impl Iterator<Item = &'a Term>) -> Result<(), CacheError> {
        if let Some(reader) = &mut self.projection {
            reader.include(&mut self.index, terms)?;
        }
        Ok(())
    }

    /// In frozen mode a live excerpt must agree with the indexed bytes.
    /// This does not check other files or discover new paths.
    ///
    /// `path` is relative to the source root, as stored in the index. Returns
    /// [`CacheError::SourceChanged`] if the text differs or the path is not
    /// indexed. Loads that are not frozen always return `Ok`.
    ///
    /// ```
    /// # use std::collections::HashSet;
    /// # use rust_stemmers::{Algorithm, Stemmer};
    /// # use repo_reaper_tokenizer::Config;
    /// # use std::fs;
    /// # use repo_reaper_reader::IndexMode;
    /// use std::path::Path;
    ///
    /// use repo_reaper_cache::{CacheError, Layout, open_frozen, prepare};
    /// # let config = Config {
    /// #     n_grams: 1,
    /// #     stemmer: Stemmer::create(Algorithm::English),
    /// #     stop_words: HashSet::new(),
    /// # };
    /// # let dir = tempfile::tempdir()?;
    /// # let root = dir.path();
    /// # let cache = root.join(".rr");
    /// # let layout = Layout { mode: IndexMode::Lexical, respect_gitignore: true };
    /// fs::write(root.join("a.txt"), "alpha")?;
    /// prepare(root, Some(&cache), &config, layout, false, None)?;
    ///
    /// let loaded = open_frozen(root, &cache, &config, layout, None)?;
    /// assert!(loaded.verify_source(Path::new("a.txt"), "alpha").is_ok());
    /// assert!(matches!(
    ///     loaded.verify_source(Path::new("a.txt"), "edited"),
    ///     Err(CacheError::SourceChanged)
    /// ));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn verify_source(&self, path: &Path, source: &str) -> Result<(), CacheError> {
        if let Some(hashes) = &self.frozen {
            let id = self.index.doc_id(path).ok_or(CacheError::SourceChanged)?;
            let n = hashes
                .binary_search_by_key(&id, |entry| entry.0)
                .map_err(|_| CacheError::SourceChanged)?;
            if &hashes[n].1 != blake3::hash(source.as_bytes()).as_bytes() {
                return Err(CacheError::SourceChanged);
            }
        }
        Ok(())
    }
}

/// Keeps a complete index in step with its source tree.
///
/// Only complete, unrestricted loads can be refreshed or written back. Take it
/// from [`Loaded::tracker`] and use it only with the index it was loaded with.
///
/// ```
/// # use std::collections::HashSet;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # use repo_reaper_tokenizer::Config;
/// # use std::fs;
/// # use repo_reaper_reader::IndexMode;
/// use repo_reaper_cache::{Layout, Status, prepare};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: HashSet::new(),
/// # };
/// # let dir = tempfile::tempdir()?;
/// # let root = dir.path();
/// # let layout = Layout { mode: IndexMode::Lexical, respect_gitignore: true };
/// // Without a directory the index is tracked in memory only.
/// let mut loaded = prepare(root, None, &config, layout, false, None)?;
/// let mut tracker = loaded.tracker.take().expect("a complete load has a tracker");
///
/// fs::write(root.join("a.txt"), "alpha")?;
/// let status = tracker.refresh(&mut loaded.index, &config)?;
/// assert_eq!(status, Status::Updated { changed: 1, removed: 0 });
/// assert_eq!(loaded.index.num_docs(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct Tracker {
    corpus: FileSystemIndexCorpus,
    previous: Fingerprints,
    directory: Option<PathBuf>,
    key: Key,
}

impl Tracker {
    /// Reconcile the current set of visible files after a group of changes.
    ///
    /// Reads and hashes every visible file. Returns [`Status::Reused`] if none
    /// differ, [`Status::Updated`] after applying the differences to `index`,
    /// or [`Status::Built`] after replacing it when too much changed. The last
    /// two also rewrite the snapshot if there is a directory.
    ///
    /// Fails with [`CacheError::Incompatible`], leaving `index` alone, if
    /// `config` has different n-grams or stop words from the original load.
    /// If the snapshot cannot be written, `index` is already updated.
    ///
    /// ```
    /// # use std::collections::HashSet;
    /// # use rust_stemmers::{Algorithm, Stemmer};
    /// # use repo_reaper_tokenizer::Config;
    /// # use std::fs;
    /// # use repo_reaper_reader::IndexMode;
    /// use repo_reaper_cache::{Layout, Status, prepare};
    /// use repo_reaper_types::Term;
    /// # let config = Config {
    /// #     n_grams: 1,
    /// #     stemmer: Stemmer::create(Algorithm::English),
    /// #     stop_words: HashSet::new(),
    /// # };
    /// # let dir = tempfile::tempdir()?;
    /// # let root = dir.path();
    /// # let cache = root.join(".rr");
    /// # let layout = Layout { mode: IndexMode::Lexical, respect_gitignore: true };
    /// fs::write(root.join("a.txt"), "alpha")?;
    /// let mut loaded = prepare(root, Some(&cache), &config, layout, false, None)?;
    /// let mut tracker = loaded.tracker.take().expect("a complete load has a tracker");
    /// assert_eq!(tracker.refresh(&mut loaded.index, &config)?, Status::Reused);
    ///
    /// fs::write(root.join("a.txt"), "beta")?;
    /// let status = tracker.refresh(&mut loaded.index, &config)?;
    /// assert_eq!(status, Status::Updated { changed: 1, removed: 0 });
    /// assert_eq!(loaded.index.doc_freq(&Term("alpha".into())), 0);
    /// assert_eq!(loaded.index.doc_freq(&Term("beta".into())), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "rr.cache.refresh", skip_all)
    )]
    pub fn refresh(
        &mut self,
        index: &mut InvertedIndex,
        config: &Config,
    ) -> Result<Status, CacheError> {
        if self.key.tokenizer != config_hash(config) {
            return Err(CacheError::Incompatible);
        }
        let status = if let Some(delta) = changes(&self.corpus, std::mem::take(&mut self.previous))
        {
            if delta.changed.is_empty() && delta.removed.is_empty() {
                self.previous = delta.current;
                return Ok(Status::Reused);
            }
            let status = Status::Updated {
                changed: delta.changed.len(),
                removed: delta.removed.len(),
            };
            index.replace_batch(&delta.removed, delta.changed, config, self.key.layout.mode);
            self.previous = delta.current;
            status
        } else {
            (*index, self.previous) = build(&self.corpus, config, self.key.layout.mode);
            Status::Built
        };
        self.persist(index)?;
        Ok(status)
    }

    fn persist(&self, index: &InvertedIndex) -> Result<(), CacheError> {
        if let Some(dir) = &self.directory {
            format::write(dir, self.key.clone(), index, &self.previous)?;
        }
        Ok(())
    }
}

struct RecordingCorpus<'a> {
    source: &'a FileSystemIndexCorpus,
    fingerprints: RefCell<Fingerprints>,
}

fn fingerprint(doc: &IndexCorpusDocument) -> [u8; 32] {
    *blake3::hash(doc.content.as_bytes()).as_bytes()
}

impl IndexCorpus for RecordingCorpus<'_> {
    fn scan(&self) -> IndexCorpusScan {
        let mut documents = Vec::new();
        let report = self.process(std::convert::identity, |doc| documents.push(doc));
        IndexCorpusScan {
            documents,
            skipped_documents: report.skipped_documents,
        }
    }

    fn process<T: Send>(
        &self,
        map: impl Fn(IndexCorpusDocument) -> T + Sync,
        mut consume: impl FnMut(T),
    ) -> IndexBuildReport {
        let mut recorded = self.fingerprints.borrow_mut();
        self.source.process(
            |doc| (doc.path.clone(), fingerprint(&doc), map(doc)),
            |(path, hash, value)| {
                recorded.insert(path, hash);
                consume(value);
            },
        )
    }
}

/// Accumulate only a bounded overlay. Large changes use the streaming builder.
#[derive(Default)]
struct Delta {
    changed: Vec<IndexCorpusDocument>,
    removed: Vec<PathBuf>,
    current: Fingerprints,
}

impl Delta {
    /// Bound the cost of reanalyzing edits on subsequent projected reads.
    /// A larger change set is folded into a new persistent snapshot.
    fn small(&self) -> bool {
        self.changed.len() + self.removed.len() <= MAX_CHANGED_FILES
            && self
                .changed
                .iter()
                .map(|doc| doc.content.len())
                .sum::<usize>()
                <= 512 * 1024
    }
}

#[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.cache.validate", skip_all, fields(files = previous.len())))]
fn changes(source: &FileSystemIndexCorpus, mut previous: Fingerprints) -> Option<Delta> {
    let max_files = (previous.len() / 8).clamp(8, MAX_CHANGED_FILES);
    let pending = Mutex::new(Pending::default());
    // On the common unchanged path only borrow a key from the previous map.
    // The mutex is touched solely by workers that discovered a change.
    let keys = source.try_map_files(|doc| {
        let hash = fingerprint(&doc);
        let old = previous.get_key_value(&doc.path);
        if old.is_none_or(|(_, h)| h != &hash) {
            pending.lock().ok()?.push(doc, hash, max_files)?;
        }
        Some(old.map(|(key, _)| key))
    })?;
    let removed: Vec<_> = if keys.iter().flatten().count() == previous.len() {
        Vec::new()
    } else {
        let seen: HashSet<_> = keys.into_iter().flatten().collect();
        previous
            .keys()
            .filter(|p| !seen.contains(*p))
            .cloned()
            .collect()
    };
    for path in &removed {
        previous.remove(path);
    }
    let changed = pending
        .into_inner()
        .ok()?
        .docs
        .into_iter()
        .map(|(doc, hash)| {
            previous.insert(doc.path.clone(), hash);
            doc
        })
        .collect();
    Some(Delta {
        changed,
        removed,
        current: previous,
    })
}

#[derive(Default)]
struct Pending {
    bytes: usize,
    docs: Vec<(IndexCorpusDocument, [u8; 32])>,
}

impl Pending {
    /// Enforce the overlay limit before retaining a worker's source buffer.
    fn push(&mut self, doc: IndexCorpusDocument, hash: [u8; 32], limit: usize) -> Option<()> {
        let bytes = self.bytes.checked_add(doc.content.len())?;
        if bytes > 8 * 1024 * 1024 || self.docs.len() >= limit {
            return None;
        }
        self.bytes = bytes;
        self.docs.push((doc, hash));
        Some(())
    }
}

fn build(
    corpus: &FileSystemIndexCorpus,
    config: &Config,
    mode: IndexMode,
) -> (InvertedIndex, Fingerprints) {
    let recording = RecordingCorpus {
        source: corpus,
        fingerprints: RefCell::default(),
    };
    let result = InvertedIndex::with_mode(&recording, config, mode);
    (result.index, recording.fingerprints.into_inner())
}

/// Use exactly the existing snapshot without walking the source tree or
/// writing to disk. Callers that read live text must use `verify_source`
/// before displaying it. Pending edits are intentionally invisible.
///
/// `selected` limits the load to those analyzed terms, and
/// [`Loaded::include`] can add more later. `None` loads every term.
///
/// Fails if the snapshot is missing, damaged or was built for another root,
/// layout or tokenizer configuration. Damage to a posting list is only noticed
/// when its term is loaded.
///
/// ```
/// # use std::collections::HashSet;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # use repo_reaper_tokenizer::Config;
/// # use std::fs;
/// # use repo_reaper_reader::IndexMode;
/// use std::path::Path;
///
/// use repo_reaper_cache::{Layout, Status, open_frozen, prepare};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: HashSet::new(),
/// # };
/// # let dir = tempfile::tempdir()?;
/// # let root = dir.path();
/// # let cache = root.join(".rr");
/// # let layout = Layout { mode: IndexMode::Lexical, respect_gitignore: true };
/// fs::write(root.join("a.txt"), "alpha")?;
/// prepare(root, Some(&cache), &config, layout, false, None)?;
/// fs::write(root.join("b.txt"), "beta")?;
///
/// let loaded = open_frozen(root, &cache, &config, layout, None)?;
/// assert_eq!(loaded.status, Status::Frozen);
/// assert_eq!(loaded.index.num_docs(), 1);
/// assert_eq!(loaded.index.doc_id(Path::new("b.txt")), None);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(name = "rr.cache.frozen", skip_all)
)]
pub fn open_frozen(
    root: &Path,
    directory: &Path,
    config: &Config,
    layout: Layout,
    selected: Option<&HashSet<&Term>>,
) -> Result<Loaded, CacheError> {
    let key = Key::new(root.canonicalize()?, config, layout);
    // Only excerpts need a digest lookup. Keep one entry per document,
    // including after deletes leave gaps in the sorted IDs.
    let (snapshot, hashes) = format::Snapshot::open::<_, FrozenHashes>(directory, &key, |d| d.id)?;
    if hashes.windows(2).any(|w| w[0].0 >= w[1].0) {
        return Err(CacheError::Invalid);
    }
    let (index, projection) = if let Some(terms) = selected {
        let (index, projection) = snapshot.project(terms, Delta::default(), config, layout.mode)?;
        (index, Some(projection))
    } else {
        (snapshot.read()?, None)
    };
    Ok(Loaded {
        index,
        status: Status::Frozen,
        projection,
        tracker: None,
        frozen: Some(hashes),
    })
}

/// Open a cache scoped to a canonical source root and layout. A cache miss,
/// incompatible schema or invalid checksum falls back to a complete rebuild.
/// Only request a projection when all terms the ranker will read are known.
///
/// - `root` is a directory or a single file. Indexed paths are relative to the
///   directory, or to the file's parent.
/// - `directory` holds the snapshot. It is created if missing and never
///   indexed. With `None` the index is built in memory.
/// - `reindex` ignores any existing snapshot and builds a new one.
/// - `selected` limits a cached load to those analyzed terms. Small edits are
///   then applied in memory ([`Status::Overlay`]). After a rebuild or a larger
///   edit the index holds every term.
///
/// Every visible file is read and hashed, even when the snapshot is reused.
/// The stemmer is not part of the compatibility check, so pass `reindex` after
/// changing it.
///
/// ```
/// # use std::collections::HashSet;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # use repo_reaper_tokenizer::Config;
/// # use std::fs;
/// # use repo_reaper_reader::IndexMode;
/// use repo_reaper_cache::{Layout, Status, prepare};
/// use repo_reaper_types::Term;
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: HashSet::new(),
/// # };
/// # let dir = tempfile::tempdir()?;
/// # let root = dir.path();
/// # let cache = root.join(".rr");
/// # let layout = Layout { mode: IndexMode::Lexical, respect_gitignore: true };
/// fs::write(root.join("a.txt"), "alpha")?;
/// prepare(root, Some(&cache), &config, layout, false, None)?;
/// fs::write(root.join("b.txt"), "alpha beta")?;
///
/// let alpha = Term("alpha".into());
/// let terms = HashSet::from([&alpha]);
/// let loaded = prepare(root, Some(&cache), &config, layout, false, Some(&terms))?;
/// assert_eq!(loaded.status, Status::Overlay { changed: 1, removed: 0 });
/// assert_eq!(loaded.index.doc_freq(&alpha), 2);
/// assert_eq!(loaded.index.vocabulary_size(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.cache.prepare", skip_all, fields(reindex = reindex)))]
pub fn prepare(
    root: &Path,
    directory: Option<&Path>,
    config: &Config,
    layout: Layout,
    reindex: bool,
    selected: Option<&HashSet<&Term>>,
) -> Result<Loaded, CacheError> {
    let root = root.canonicalize()?;
    let prefix = if root.is_file() {
        root.parent()
    } else {
        Some(root.as_path())
    };
    let mut corpus =
        FileSystemIndexCorpus::new(&root, prefix).with_respect_gitignore(layout.respect_gitignore);
    let directory = directory
        .map(|dir| {
            fs::create_dir_all(dir)?;
            dir.canonicalize()
        })
        .transpose()?;
    if let Some(dir) = &directory {
        if dir == &root {
            return Err(CacheError::SameDirectory);
        }
        corpus = corpus.excluding(dir);
    }
    let key = Key::new(root, config, layout);
    if !reindex
        && let Some(dir) = &directory
        && let Ok((snapshot, previous)) = format::Snapshot::open(dir, &key, |d| d.path.clone())
        && let Some(delta) = changes(&corpus, previous)
    {
        let clean = delta.changed.is_empty() && delta.removed.is_empty();
        if let Some(terms) = selected.filter(|_| delta.small()) {
            let status = if clean {
                Status::Reused
            } else {
                Status::Overlay {
                    changed: delta.changed.len(),
                    removed: delta.removed.len(),
                }
            };
            if let Ok((index, projection)) = snapshot.project(terms, delta, config, layout.mode) {
                #[cfg(feature = "tracing")]
                tracing::info!(action = ?status, "cache ready");
                return Ok(Loaded {
                    index,
                    status,
                    projection: Some(projection),
                    tracker: None,
                    frozen: None,
                });
            }
        } else if let Ok(mut index) = snapshot.read() {
            let tracker = Tracker {
                corpus,
                previous: delta.current,
                directory,
                key,
            };
            let status = if clean {
                Status::Reused
            } else {
                let status = Status::Updated {
                    changed: delta.changed.len(),
                    removed: delta.removed.len(),
                };
                index.replace_batch(&delta.removed, delta.changed, config, layout.mode);
                tracker.persist(&index)?;
                status
            };
            #[cfg(feature = "tracing")]
            tracing::info!(action = ?status, "cache ready");
            return Ok(Loaded {
                index,
                status,
                projection: None,
                tracker: selected.is_none().then_some(tracker),
                frozen: None,
            });
        }
    }
    let (index, previous) = build(&corpus, config, layout.mode);
    let tracker = Tracker {
        corpus,
        previous,
        directory,
        key,
    };
    tracker.persist(&index)?;
    Ok(Loaded {
        index,
        projection: None,
        status: Status::Built,
        tracker: selected.is_none().then_some(tracker),
        frozen: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_rejects_a_file_before_exceeding_either_limit() {
        let file = || IndexCorpusDocument {
            path: "file".into(),
            content: "x".into(),
            file_size_bytes: 1,
        };
        let limit = 8 * 1024 * 1024;
        let mut pending = Pending {
            bytes: limit - 1,
            ..Default::default()
        };
        pending.push(file(), [0; 32], 8).unwrap();
        assert!(pending.push(file(), [0; 32], 8).is_none());
        assert_eq!(pending.docs.len(), 1);
        assert_eq!(pending.bytes, limit);
        let mut pending = Pending::default();
        pending.push(file(), [0; 32], 1).unwrap();
        assert!(pending.push(file(), [0; 32], 1).is_none());
        assert_eq!(pending.docs.len(), 1);
        assert_eq!(pending.bytes, 1);
    }
}
