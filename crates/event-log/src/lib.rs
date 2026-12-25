//! Append-only log of file changes, replayed into an index.
//!
//! Append an [`IndexEvent`] as each file changes. Later, read the log back and
//! replay it to bring an older [`InvertedIndex`] up to date without a rebuild.
//! Events record only which path changed, so replay reads each file as it is
//! at that moment, not as it was when the event was appended.
//!
//! ```
//! use std::{collections::HashMap, fs, path::Path};
//!
//! use repo_reaper_event_log::{
//!     IndexEvent, UpdateMode, append_event, clear_events, read_events, replay_events,
//! };
//! use repo_reaper_index::InvertedIndex;
//! use repo_reaper_types::Term;
//!
//! let source = tempfile::tempdir()?;
//! let index_dir = tempfile::tempdir()?;
//! let path = source.path().join("a.rs");
//! let whole_file = |text: &str| HashMap::from([(Term(text.to_owned()), 1)]);
//!
//! fs::write(&path, "old")?;
//! let mut index = InvertedIndex::new(source.path(), whole_file, None::<&Path>);
//!
//! fs::write(&path, "new")?;
//! append_event(index_dir.path(), &IndexEvent::FileModified { path })?;
//!
//! let events = read_events(index_dir.path())?;
//! replay_events(&mut index, &events, UpdateMode::Plain(&whole_file));
//! clear_events(index_dir.path())?;
//!
//! assert_eq!(index.doc_freq(&Term("old".to_owned())), 0);
//! assert_eq!(index.doc_freq(&Term("new".to_owned())), 1);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::{
    collections::HashMap,
    fs::{self, OpenOptions},
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
};

use repo_reaper_index::InvertedIndex;
use repo_reaper_one_indexed::OneIndexed;
use repo_reaper_tokenizer::Config;
use repo_reaper_types::Term;

const EVENT_LOG_FILE: &str = "events.jsonl";

/// One change to a source file, stored as a single JSON object per log line.
///
/// The path is both where replay reads the file and its key in the index, so
/// it must match the path the document was indexed under.
///
/// ```
/// use repo_reaper_event_log::IndexEvent;
///
/// let event = IndexEvent::FileAdded { path: "src/lib.rs".into() };
/// let json = serde_json::to_string(&event)?;
///
/// assert_eq!(json, r#"{"kind":"file_added","path":"src/lib.rs"}"#);
/// assert_eq!(serde_json::from_str::<IndexEvent>(&json)?, event);
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum IndexEvent {
    /// A file appeared. Replay treats this exactly like [`Self::FileModified`].
    FileAdded {
        /// File to read and index.
        path: PathBuf,
    },
    /// A file's content changed. Replay replaces its postings, or removes the
    /// document if the file can no longer be read.
    FileModified {
        /// File to read again and reindex.
        path: PathBuf,
    },
    /// A file went away. Replay removes its document without touching the disk.
    FileDeleted {
        /// Path the document was indexed under.
        path: PathBuf,
    },
}

/// Why the log could not be read or written.
///
/// ```
/// use repo_reaper_event_log::{EventLogError, event_log_path, read_events};
///
/// let index_dir = tempfile::tempdir()?;
/// let log = event_log_path(index_dir.path());
/// std::fs::write(&log, "{\"kind\":\"file_deleted\",\"path\":\"a.rs\"}\n\nnot json\n")?;
///
/// let Err(EventLogError::Json { path, line: Some(line), .. }) = read_events(index_dir.path()) else {
///     panic!("the third line is malformed");
/// };
/// assert_eq!((path, line.get()), (log, 3));
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Debug, thiserror::Error)]
pub enum EventLogError {
    #[error("event log io failed for {path}: {source}")]
    /// Creating, opening, reading, writing or clearing the log failed.
    Io {
        /// The log file, or the index directory if creating that failed.
        path: PathBuf,
        /// The underlying filesystem error.
        #[source]
        source: io::Error,
    },
    #[error(
        "event log json failed for {path}{location}: {source}",
        location = .line.map(|n| format!(" line {n}")).unwrap_or_default()
    )]
    /// A line could not be decoded, or an event could not be encoded.
    Json {
        /// The log file.
        path: PathBuf,
        /// Line that failed to decode, or `None` when encoding failed.
        line: Option<OneIndexed>,
        /// The underlying JSON error.
        #[source]
        source: serde_json::Error,
    },
}

/// Returns where the log lives inside `index_dir`. Does not touch the disk.
///
/// ```
/// use std::path::Path;
///
/// use repo_reaper_event_log::event_log_path;
///
/// let log = event_log_path(Path::new(".index"));
/// assert_eq!(log, Path::new(".index/events.jsonl"));
/// ```
pub fn event_log_path(index_dir: &Path) -> PathBuf {
    index_dir.join(EVENT_LOG_FILE)
}

/// Adds one event to the end of the log, creating `index_dir` and the log file
/// if they are missing.
///
/// The event is encoded before anything is created or written, so one that
/// cannot be encoded leaves the log unchanged. The write itself is neither
/// atomic nor synced to disk, and concurrent writers can interleave. A crash or
/// full disk may leave a partial line, which makes later [`read_events`] calls
/// fail rather than skip a lost event.
///
/// # Errors
///
/// [`EventLogError::Json`] with no line if the event cannot be encoded because
/// its path is not valid UTF-8. [`EventLogError::Io`] if the directory or file
/// cannot be created or opened, or the event cannot be written.
///
/// ```
/// use repo_reaper_event_log::{IndexEvent, append_event, read_events};
///
/// let root = tempfile::tempdir()?;
/// let index_dir = root.path().join("not/created/yet");
/// let added = IndexEvent::FileAdded { path: "a.rs".into() };
/// let deleted = IndexEvent::FileDeleted { path: "a.rs".into() };
///
/// append_event(&index_dir, &added)?;
/// append_event(&index_dir, &deleted)?;
///
/// assert_eq!(read_events(&index_dir)?, [added, deleted]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn append_event(index_dir: &Path, event: &IndexEvent) -> Result<(), EventLogError> {
    let path = event_log_path(index_dir);
    let mut line = serde_json::to_vec(event).map_err(|source| EventLogError::Json {
        path: path.clone(),
        line: None,
        source,
    })?;
    line.push(b'\n');

    fs::create_dir_all(index_dir).map_err(|source| EventLogError::Io {
        path: index_dir.to_path_buf(),
        source,
    })?;
    let mut file = OpenOptions::new()
        .append(true)
        .create(true)
        .open(&path)
        .map_err(|source| EventLogError::Io {
            path: path.clone(),
            source,
        })?;
    file.write_all(&line)
        .map_err(|source| EventLogError::Io { path, source })
}

/// Reads every event, oldest first. A missing log is an empty one, and blank
/// lines are skipped.
///
/// # Errors
///
/// [`EventLogError::Io`] if the log cannot be read or has more than
/// `usize::MAX` lines. [`EventLogError::Json`] at the first malformed line.
/// Events before that line are not returned.
///
/// ```
/// use repo_reaper_event_log::{IndexEvent, append_event, read_events};
///
/// let index_dir = tempfile::tempdir()?;
/// assert_eq!(read_events(index_dir.path())?, []);
///
/// let event = IndexEvent::FileModified { path: "src/lib.rs".into() };
/// append_event(index_dir.path(), &event)?;
/// assert_eq!(read_events(index_dir.path())?, [event]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn read_events(index_dir: &Path) -> Result<Vec<IndexEvent>, EventLogError> {
    let path = event_log_path(index_dir);
    if !path.exists() {
        return Ok(Vec::new());
    }

    let file = fs::File::open(&path).map_err(|source| EventLogError::Io {
        path: path.clone(),
        source,
    })?;
    let mut events = Vec::new();
    let mut next_line = Some(OneIndexed::MIN);
    for line in io::BufReader::new(file).lines() {
        let number = next_line.ok_or_else(|| EventLogError::Io {
            path: path.clone(),
            source: io::Error::new(io::ErrorKind::InvalidData, "too many event log lines"),
        })?;
        next_line = number.checked_add(1);
        let line = line.map_err(|source| EventLogError::Io {
            path: path.clone(),
            source,
        })?;
        if line.trim().is_empty() {
            continue;
        }
        let event = serde_json::from_str(&line).map_err(|source| EventLogError::Json {
            path: path.clone(),
            line: Some(number),
            source,
        })?;
        events.push(event);
    }
    Ok(events)
}

/// Empties the log, creating the file if it is missing.
///
/// Call this once the replayed index is saved; until then the log is the only
/// record of those changes.
///
/// # Errors
///
/// [`EventLogError::Io`] if the file cannot be written. Unlike
/// [`append_event`], this fails if `index_dir` does not exist.
///
/// ```
/// use repo_reaper_event_log::{IndexEvent, append_event, clear_events, event_log_path, read_events};
///
/// let index_dir = tempfile::tempdir()?;
/// append_event(index_dir.path(), &IndexEvent::FileDeleted { path: "a.rs".into() })?;
///
/// clear_events(index_dir.path())?;
///
/// assert_eq!(read_events(index_dir.path())?, []);
/// assert!(event_log_path(index_dir.path()).exists());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn clear_events(index_dir: &Path) -> Result<(), EventLogError> {
    let path = event_log_path(index_dir);
    fs::write(&path, b"").map_err(|source| EventLogError::Io { path, source })
}

/// How to analyze added and modified files. Use the same mode and analyzer
/// that built the index. Deletions only need the document path.
///
/// ```
/// use repo_reaper_event_log::{IndexEvent, UpdateMode, apply_event};
/// use repo_reaper_index::InvertedIndex;
/// use repo_reaper_tokenizer::{Config, n_gram_transform};
///
/// let config = Config::default();
/// let analyze = |text: &str| n_gram_transform(text, &config);
/// let mut index = InvertedIndex::default();
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("note.txt");
/// std::fs::write(&path, "hello")?;
/// let added = IndexEvent::FileAdded { path };
/// apply_event(&mut index, &added, UpdateMode::Plain(&analyze));
/// assert_eq!(index.num_docs(), 1);
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Clone, Copy)]
pub enum UpdateMode<'a> {
    /// Map the file's contents to term counts with a custom analyzer.
    Plain(&'a (dyn Fn(&str) -> HashMap<Term, u32> + Sync)),
    /// Rebuild the document's fields with [`InvertedIndex::update_fielded`].
    Fielded(&'a Config),
}

/// Applies events to `index` in slice order, as repeated [`apply_event`] calls.
///
/// Each added or modified event reads its file again, so a path that appears
/// several times is indexed several times and ends in its current state.
///
/// ```
/// use std::{collections::HashMap, fs};
///
/// use repo_reaper_event_log::{IndexEvent, UpdateMode, replay_events};
/// use repo_reaper_index::InvertedIndex;
/// use repo_reaper_types::Term;
///
/// let source = tempfile::tempdir()?;
/// let (kept, dropped) = (source.path().join("kept.rs"), source.path().join("dropped.rs"));
/// let whole_file = |text: &str| HashMap::from([(Term(text.to_owned()), 1)]);
/// let mut index = InvertedIndex::default();
/// fs::write(&kept, "kept")?;
/// fs::write(&dropped, "dropped")?;
///
/// let events = [
///     IndexEvent::FileAdded { path: kept.clone() },
///     IndexEvent::FileAdded { path: dropped.clone() },
///     IndexEvent::FileDeleted { path: dropped.clone() },
/// ];
/// replay_events(&mut index, &events, UpdateMode::Plain(&whole_file));
///
/// assert_eq!(index.num_docs(), 1);
/// assert!(index.doc_id(&kept).is_some());
/// assert!(index.doc_id(&dropped).is_none());
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn replay_events(index: &mut InvertedIndex, events: &[IndexEvent], mode: UpdateMode<'_>) {
    for event in events {
        apply_event(index, event, mode);
    }
}

/// Applies one event to `index`, reading the file from disk if it was added or
/// modified. If the file cannot be read, its document is removed from the index.
///
/// ```
/// use std::fs;
///
/// use repo_reaper_event_log::{IndexEvent, UpdateMode, apply_event};
/// use repo_reaper_index::InvertedIndex;
/// use repo_reaper_tokenizer::Config;
/// use repo_reaper_types::DocumentField;
///
/// let source = tempfile::tempdir()?;
/// let path = source.path().join("a.rs");
/// let config = Config::default();
/// let mode = UpdateMode::Fielded(&config);
/// let mut index = InvertedIndex::default();
///
/// fs::write(&path, "hello")?;
/// let added = IndexEvent::FileAdded { path: path.clone() };
/// apply_event(&mut index, &added, mode);
/// assert_eq!(index.avg_field_length(DocumentField::Content), 1.0);
///
/// fs::remove_file(&path)?;
/// apply_event(&mut index, &added, mode);
/// assert_eq!(index.num_docs(), 0);
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn apply_event(index: &mut InvertedIndex, event: &IndexEvent, mode: UpdateMode<'_>) {
    match event {
        IndexEvent::FileAdded { path } | IndexEvent::FileModified { path } => match mode {
            UpdateMode::Plain(transform) => index.update(path, transform),
            UpdateMode::Fielded(config) => index.update_fielded(path, config),
        },
        IndexEvent::FileDeleted { path } => index.remove_document(path),
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, fs};

    use repo_reaper_index::InvertedIndex;
    use repo_reaper_tokenizer::Config;
    use repo_reaper_types::{DocumentField, Term};

    use super::{
        EventLogError, IndexEvent, UpdateMode, append_event, apply_event, clear_events,
        event_log_path, read_events, replay_events,
    };

    fn transform(content: &str) -> HashMap<Term, u32> {
        content
            .split_whitespace()
            .fold(HashMap::new(), |mut acc, word| {
                *acc.entry(Term(word.to_string())).or_insert(0) += 1;
                acc
            })
    }

    #[test]
    fn plain_replay_replaces_old_postings() {
        let source = tempfile::tempdir().unwrap();
        let index_dir = tempfile::tempdir().unwrap();
        let path = source.path().join("a.rs");
        fs::write(&path, "old").unwrap();
        let mut index = InvertedIndex::new(source.path(), transform, None::<&std::path::Path>);
        fs::write(&path, "new").unwrap();

        append_event(index_dir.path(), &IndexEvent::FileModified { path }).unwrap();
        let events = read_events(index_dir.path()).unwrap();
        replay_events(&mut index, &events, UpdateMode::Plain(&transform));

        assert!(index.get_postings(&Term("old".to_string())).is_none());
        assert!(index.get_postings(&Term("new".to_string())).is_some());
    }

    #[test]
    fn fielded_replay_replaces_field_postings() {
        let source = tempfile::tempdir().unwrap();
        let path = source.path().join("a.rs");
        let config = Config::default();
        let mode = UpdateMode::Fielded(&config);
        let mut index = InvertedIndex::default();
        fs::write(&path, "// before").unwrap();
        let added = IndexEvent::FileAdded { path: path.clone() };
        apply_event(&mut index, &added, mode);
        let id = index.doc_id(&path).unwrap();
        assert_eq!(index.doc_freq(&Term("before".into())), 1);

        fs::write(&path, "// after").unwrap();
        replay_events(&mut index, &[IndexEvent::FileModified { path }], mode);

        assert!(index.get_postings(&Term("before".into())).is_none());
        let postings = index.get_postings(&Term("after".into())).unwrap();
        let entry = postings.get(&id).unwrap();
        assert_eq!(entry.field_term_freq(DocumentField::Comment), 1);
    }

    #[test]
    fn both_modes_apply_deletes_in_order_and_drop_missing_files() {
        let source = tempfile::tempdir().unwrap();
        let path = source.path().join("a.rs");
        let config = Config::default();
        let events = [
            IndexEvent::FileAdded { path: path.clone() },
            IndexEvent::FileDeleted { path: path.clone() },
        ];
        let modified = IndexEvent::FileModified { path: path.clone() };
        for mode in [UpdateMode::Plain(&transform), UpdateMode::Fielded(&config)] {
            let mut index = InvertedIndex::default();
            fs::write(&path, "hello").unwrap();
            replay_events(&mut index, &events, mode);
            assert_eq!(index.num_docs(), 0);

            apply_event(&mut index, &events[0], mode);
            assert_eq!(index.num_docs(), 1);
            fs::remove_file(&path).unwrap();
            apply_event(&mut index, &modified, mode);
            assert_eq!(index.num_docs(), 0);
        }
    }

    #[test]
    fn clearing_events_compacts_replay_log() {
        let index_dir = tempfile::tempdir().unwrap();
        append_event(
            index_dir.path(),
            &IndexEvent::FileDeleted {
                path: "a.rs".into(),
            },
        )
        .unwrap();

        clear_events(index_dir.path()).unwrap();

        assert!(read_events(index_dir.path()).unwrap().is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn failed_serialization_leaves_the_log_unchanged() {
        use std::{ffi::OsStr, os::unix::ffi::OsStrExt};

        let index_dir = tempfile::tempdir().unwrap();
        let log = event_log_path(index_dir.path());
        let before = IndexEvent::FileAdded {
            path: "a.rs".into(),
        };
        let unencodable = IndexEvent::FileModified {
            path: OsStr::from_bytes(b"x\xff").into(),
        };
        let after = IndexEvent::FileDeleted {
            path: "a.rs".into(),
        };
        append_event(index_dir.path(), &before).unwrap();
        let contents = fs::read(&log).unwrap();

        let error = append_event(index_dir.path(), &unencodable).unwrap_err();

        assert!(matches!(error, EventLogError::Json { path, line: None, .. } if path == log));
        assert_eq!(fs::read(&log).unwrap(), contents);
        append_event(index_dir.path(), &after).unwrap();
        assert_eq!(read_events(index_dir.path()).unwrap(), [before, after]);
    }
}
