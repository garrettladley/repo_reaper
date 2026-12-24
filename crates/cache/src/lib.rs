//! Incremental ranked snapshots. Validate the exact source bytes the index
//! sees, independently of file timestamps or a running filesystem watcher.

mod format;

use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    fs, io,
    path::{Path, PathBuf},
};

use repo_reaper_index::{
    FileSystemIndexCorpus, IndexBuildReport, IndexCorpus, IndexCorpusDocument, IndexCorpusScan,
    IndexMode, InvertedIndex, snapshot::config_hash,
};
use repo_reaper_tokenizer::Config;
use repo_reaper_types::Term;
use serde::{Deserialize, Serialize};

type Fingerprints = HashMap<PathBuf, [u8; 32]>;

#[derive(Debug, thiserror::Error)]
pub enum CacheError {
    #[error("could not access the search cache: {0}")]
    Io(#[from] io::Error),
    #[error("could not encode or decode a search cache record: {0}")]
    Codec(#[from] postcard::Error),
    #[error("the search cache is incomplete or inconsistent")]
    Invalid,
    #[error("the search cache was built with a different configuration")]
    Incompatible,
    #[error("the index directory must be separate from the search root")]
    SameDirectory,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Layout {
    pub fielded: bool,
    pub respect_gitignore: bool,
}

#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
struct Key {
    root: PathBuf,
    layout: Layout,
    tokenizer: u64,
    syntax: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Status {
    Built,
    Reused,
    Updated { changed: usize, removed: usize },
}

pub struct Loaded {
    /// The cache retains field statistics and positions, omitting captured
    /// source fragments and syntax spans. If a term projection was requested,
    /// this index is only valid for that query. Never use a projection for
    /// feedback or cosine norms.
    pub index: InvertedIndex,
    pub status: Status,
    pub tracker: Option<Tracker>,
}

/// Only complete, unrestricted loads can be refreshed or written back.
pub struct Tracker {
    corpus: FileSystemIndexCorpus,
    previous: Fingerprints,
    directory: Option<PathBuf>,
    key: Key,
}

impl Tracker {
    /// Reconcile the current set of visible files after a group of changes.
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
        let status = if let Some(delta) = changes(&self.corpus, &self.previous) {
            if delta.changed.is_empty() && delta.removed.is_empty() {
                return Ok(Status::Reused);
            }
            let status = Status::Updated {
                changed: delta.changed.len(),
                removed: delta.removed.len(),
            };
            index.replace_batch(
                &delta.removed,
                delta.changed,
                config,
                IndexMode::for_ranking(self.key.layout.fielded),
            );
            self.previous = delta.current;
            status
        } else {
            (*index, self.previous) = build(&self.corpus, config, self.key.layout.fielded);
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
struct Delta {
    changed: Vec<IndexCorpusDocument>,
    removed: Vec<PathBuf>,
    current: Fingerprints,
}

#[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.cache.validate", skip_all, fields(files = previous.len())))]
fn changes(source: &FileSystemIndexCorpus, previous: &Fingerprints) -> Option<Delta> {
    let mut current = Fingerprints::with_capacity(previous.len());
    let mut changed = Vec::new();
    let mut pending_bytes = 0usize;
    let max_files = (previous.len() / 8).clamp(8, 256);
    source.process(
        |doc| {
            let hash = fingerprint(&doc);
            let same = previous.get(&doc.path) == Some(&hash);
            (doc.path.clone(), hash, (!same).then_some(doc))
        },
        |(path, hash, doc)| {
            current.insert(path, hash);
            if let Some(doc) = doc {
                pending_bytes = pending_bytes.saturating_add(doc.content.len());
                if pending_bytes <= 8 * 1024 * 1024 && changed.len() <= max_files {
                    changed.push(doc);
                }
            }
        },
    );
    if pending_bytes > 8 * 1024 * 1024 || changed.len() > max_files {
        return None;
    }
    let removed = previous
        .keys()
        .filter(|p| !current.contains_key(*p))
        .cloned()
        .collect();
    Some(Delta {
        changed,
        removed,
        current,
    })
}

fn build(
    corpus: &FileSystemIndexCorpus,
    config: &Config,
    fielded: bool,
) -> (InvertedIndex, Fingerprints) {
    let recording = RecordingCorpus {
        source: corpus,
        fingerprints: RefCell::default(),
    };
    let result = InvertedIndex::with_mode(&recording, config, IndexMode::for_ranking(fielded));
    (result.index, recording.fingerprints.into_inner())
}

/// Open a cache scoped to a canonical source root and layout. A cache miss,
/// incompatible schema or invalid checksum falls back to a complete rebuild.
/// Only request a projection when all terms the ranker will read are known.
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
    let key = Key {
        root,
        layout,
        tokenizer: config_hash(config),
        syntax: repo_reaper_index::HAS_SYNTAX_PARSER,
    };
    if !reindex
        && let Some(dir) = &directory
        && let Ok(snapshot) = format::Snapshot::open(dir, &key)
        && let Some(delta) = changes(&corpus, &snapshot.fingerprints)
    {
        let clean = delta.changed.is_empty() && delta.removed.is_empty();
        if let Ok(mut index) = snapshot.read(if clean { selected } else { None }) {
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
                index.replace_batch(
                    &delta.removed,
                    delta.changed,
                    config,
                    IndexMode::for_ranking(layout.fielded),
                );
                tracker.persist(&index)?;
                status
            };
            #[cfg(feature = "tracing")]
            tracing::info!(action = ?status, "cache ready");
            return Ok(Loaded {
                index,
                status,
                tracker: selected.is_none().then_some(tracker),
            });
        }
    }
    let (index, previous) = build(&corpus, config, layout.fielded);
    let tracker = Tracker {
        corpus,
        previous,
        directory,
        key,
    };
    tracker.persist(&index)?;
    Ok(Loaded {
        index,
        status: Status::Built,
        tracker: selected.is_none().then_some(tracker),
    })
}
