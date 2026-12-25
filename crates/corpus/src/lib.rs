//! Enumerate and read the documents that belong in an index.
//!
//! An [`IndexCorpus`] yields documents in a fixed order and reports the ones it
//! had to skip. [`FileSystemIndexCorpus`] is the implementation for a directory.
//!
//! ```
//! use repo_reaper_corpus::{FileSystemIndexCorpus, IndexCorpus};
//!
//! let dir = tempfile::tempdir()?;
//! std::fs::write(dir.path().join("b.rs"), "fn b() {}")?;
//! std::fs::write(dir.path().join("a.rs"), "fn a() {}")?;
//! std::fs::write(dir.path().join("logo.png"), [0x89, b'P', 0])?;
//!
//! let corpus = FileSystemIndexCorpus::new(dir.path(), Some(dir.path()));
//! let mut sizes = Vec::new();
//! let report = corpus.process(|doc| (doc.path, doc.content.len()), |row| sizes.push(row));
//!
//! assert_eq!(sizes, [("a.rs".into(), 9), ("b.rs".into(), 9)]);
//! assert_eq!(report.skipped_documents[0].path, dir.path().join("logo.png"));
//! # Ok::<(), std::io::Error>(())
//! ```

use std::{
    io,
    path::{Path, PathBuf},
};

use rayon::prelude::*;
pub use repo_reaper_fs_walk::read_source;
use repo_reaper_fs_walk::{PathOrder, with_files};

/// Map items in parallel and consume the results in input order.
///
/// `map` runs on the current rayon pool. `consume` runs on the calling thread.
/// Keep both the queue and the completed documents bounded: input is pulled in
/// batches of at most 64 items, and a batch is consumed before the next starts.
/// The indexed drain preserves input order so the consumer alone assigns
/// document IDs. With one rayon thread, items are mapped and consumed one at a
/// time.
///
/// ```
/// use repo_reaper_corpus::ordered_map;
///
/// let mut lengths = Vec::new();
/// ordered_map(["one", "three", "four"].into_iter(), str::len, |n| lengths.push(n));
/// assert_eq!(lengths, [3, 5, 4]);
/// ```
pub fn ordered_map<T: Send, U: Send>(
    input: impl Iterator<Item = T>,
    map: impl Fn(T) -> U + Sync,
    mut consume: impl FnMut(U),
) {
    let Ok(()) = try_ordered_map(input, map, |item| {
        consume(item);
        Ok::<_, std::convert::Infallible>(())
    });
}

/// Like [`ordered_map`], but stop at the first error `consume` returns.
///
/// Stop scheduling new batches on the first error in input order, and return
/// that error. Later results are dropped unseen, though `map` may already have
/// run on the rest of the batch.
///
/// ```
/// use repo_reaper_corpus::try_ordered_map;
///
/// let mut seen = Vec::new();
/// let result = try_ordered_map(["1", "2", "x", "4"].into_iter(), str::parse::<u32>, |n| {
///     seen.push(n?);
///     Ok::<_, std::num::ParseIntError>(())
/// });
///
/// assert_eq!(result, "x".parse::<u32>().map(drop));
/// assert_eq!(seen, [1, 2]);
/// ```
pub fn try_ordered_map<T: Send, U: Send, E>(
    mut input: impl Iterator<Item = T>,
    map: impl Fn(T) -> U + Sync,
    mut consume: impl FnMut(U) -> Result<(), E>,
) -> Result<(), E> {
    let upper = input.size_hint().1.unwrap_or(usize::MAX);
    if upper <= 1 || rayon::current_num_threads() == 1 {
        return input.map(map).try_for_each(consume);
    }
    let size = (rayon::current_num_threads() * 8).min(64).min(upper);
    let mut work = Vec::with_capacity(size);
    let mut results = Vec::with_capacity(size);
    loop {
        work.extend(input.by_ref().take(size));
        if work.is_empty() {
            break;
        }
        work.par_drain(..).map(&map).collect_into_vec(&mut results);
        results.drain(..).try_for_each(&mut consume)?;
    }
    Ok(())
}

/// One document's text and the path to index it under.
///
/// ```
/// use repo_reaper_corpus::{FileSystemIndexCorpus, IndexCorpus, IndexCorpusDocument};
///
/// let dir = tempfile::tempdir()?;
/// std::fs::write(dir.path().join("menu.txt"), "café")?;
///
/// let scan = FileSystemIndexCorpus::new(dir.path(), Some(dir.path())).scan();
/// assert_eq!(
///     scan.documents,
///     [IndexCorpusDocument {
///         path: "menu.txt".into(),
///         content: "café".to_owned(),
///         file_size_bytes: 5, // é takes two bytes
///     }]
/// );
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexCorpusDocument {
    /// Index key. A filesystem corpus removes its `drop_prefix` from it, so it
    /// may not be a path you can open.
    pub path: PathBuf,
    /// The full source text.
    pub content: String,
    /// Size of the source in bytes. A filesystem corpus sets it to
    /// `content.len()`.
    pub file_size_bytes: u64,
}

/// Every document of a corpus, held in memory, and those that were skipped.
///
/// [`IndexCorpus::process`] avoids holding all of the text at once.
///
/// ```
/// use repo_reaper_corpus::{FileSystemIndexCorpus, IndexCorpus};
///
/// let dir = tempfile::tempdir()?;
/// std::fs::write(dir.path().join("lib.rs"), "fn main() {}")?;
/// std::fs::write(dir.path().join("data.bin"), [0u8; 4])?;
///
/// let scan = FileSystemIndexCorpus::new(dir.path(), Some(dir.path())).scan();
/// assert_eq!(scan.documents[0].content, "fn main() {}");
/// assert_eq!(scan.skipped_documents[0].path, dir.path().join("data.bin"));
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IndexCorpusScan {
    /// Readable documents, in the order an index assigns their IDs.
    pub documents: Vec<IndexCorpusDocument>,
    /// Documents left out. A filesystem corpus lists walk errors before read
    /// errors.
    pub skipped_documents: Vec<SkippedDocument>,
}

impl IndexCorpusScan {
    /// Number of readable documents, without the skipped ones.
    ///
    /// ```
    /// use repo_reaper_corpus::{IndexCorpusDocument, IndexCorpusScan};
    ///
    /// let document = IndexCorpusDocument {
    ///     path: "a.rs".into(),
    ///     content: "fn a() {}".to_owned(),
    ///     file_size_bytes: 9,
    /// };
    /// let scan = IndexCorpusScan { documents: vec![document], ..Default::default() };
    /// assert_eq!(scan.indexed_document_count(), 1);
    /// assert_eq!(scan.skipped_document_count(), 0);
    /// ```
    pub fn indexed_document_count(&self) -> usize {
        self.documents.len()
    }

    /// Number of documents that could not be walked or read.
    ///
    /// ```
    /// use repo_reaper_corpus::{FileSystemIndexCorpus, IndexCorpus};
    ///
    /// let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.rs"), "fn a() {}")?;
    /// std::fs::write(dir.path().join("latin1.txt"), b"caf\xe9")?;
    ///
    /// let scan = FileSystemIndexCorpus::new(dir.path(), Some(dir.path())).scan();
    /// assert_eq!(scan.skipped_document_count(), 1);
    /// assert_eq!(scan.indexed_document_count(), 1);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn skipped_document_count(&self) -> usize {
        self.skipped_documents.len()
    }
}

/// A document left out of the index, and why.
///
/// ```
/// use std::path::Path;
/// use repo_reaper_corpus::{FileSystemIndexCorpus, IndexCorpus, IndexSkipReason};
///
/// // A root that does not exist is reported, not returned as an error.
/// let dir = tempfile::tempdir()?;
/// let scan = FileSystemIndexCorpus::new(dir.path().join("gone"), None::<&Path>).scan();
///
/// let skipped = &scan.skipped_documents[0];
/// assert!(matches!(skipped.reason, IndexSkipReason::Walk { .. }));
/// assert_eq!(skipped.path, Path::new(""));
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkippedDocument {
    /// For a filesystem corpus, the path on disk with no prefix dropped. Empty
    /// for walk errors, whose message names the path when it is known.
    pub path: PathBuf,
    /// Whether the walk or the read failed.
    pub reason: IndexSkipReason,
}

/// Why a document was left out of the index.
///
/// Errors are kept as text so that reports can be cloned and compared.
///
/// ```
/// use std::io::ErrorKind;
/// use repo_reaper_corpus::{FileSystemIndexCorpus, IndexCorpus, IndexSkipReason};
///
/// let dir = tempfile::tempdir()?;
/// std::fs::write(dir.path().join("data.bin"), [1, 0, 2])?;
///
/// let scan = FileSystemIndexCorpus::new(dir.path(), Some(dir.path())).scan();
/// let reason = &scan.skipped_documents[0].reason;
/// assert!(matches!(reason, IndexSkipReason::Read { kind: ErrorKind::InvalidData, .. }));
/// assert_eq!(
///     reason.to_string(),
///     "failed to read document: InvalidData: binary file contains a NUL byte"
/// );
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum IndexSkipReason {
    /// The walk could not list an entry, such as a missing root or a directory
    /// without read permission.
    #[error("failed to walk corpus: {message}")]
    Walk {
        /// Text of the walk error.
        message: String,
    },
    /// The file was listed but not read as text.
    #[error("failed to read document: {kind:?}: {message}")]
    Read {
        /// Kind of the I/O error. `InvalidData` means the file is not UTF-8 or
        /// contains a NUL byte.
        kind: io::ErrorKind,
        /// Text of the I/O error.
        message: String,
    },
}

/// What [`IndexCorpus::process`] indexed and skipped.
///
/// ```
/// use repo_reaper_corpus::{FileSystemIndexCorpus, IndexCorpus};
///
/// let dir = tempfile::tempdir()?;
/// std::fs::write(dir.path().join("a.rs"), "fn a() {}")?;
/// std::fs::write(dir.path().join("data.bin"), [0u8; 4])?;
///
/// let corpus = FileSystemIndexCorpus::new(dir.path(), Some(dir.path()));
/// let report = corpus.process(|doc| doc.path, drop);
/// assert_eq!(report.indexed_document_count, 1);
/// assert_eq!(report.skipped_documents[0].path, dir.path().join("data.bin"));
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexBuildReport {
    /// Number of documents passed to `consume`.
    pub indexed_document_count: usize,
    /// Documents left out. A filesystem corpus lists walk errors before read
    /// errors.
    pub skipped_documents: Vec<SkippedDocument>,
}

impl IndexBuildReport {
    /// Number of documents that could not be walked or read.
    ///
    /// ```
    /// use repo_reaper_corpus::{IndexBuildReport, IndexSkipReason, SkippedDocument};
    ///
    /// let report = IndexBuildReport {
    ///     indexed_document_count: 7,
    ///     skipped_documents: vec![SkippedDocument {
    ///         path: "secret.txt".into(),
    ///         reason: IndexSkipReason::Read {
    ///             kind: std::io::ErrorKind::PermissionDenied,
    ///             message: "permission denied".to_owned(),
    ///         },
    ///     }],
    /// };
    /// assert_eq!(report.skipped_document_count(), 1);
    /// ```
    pub fn skipped_document_count(&self) -> usize {
        self.skipped_documents.len()
    }
}

/// A source of documents to index.
///
/// The scan order decides document IDs, so it should be the same on every scan
/// of the same input.
///
/// ```
/// use repo_reaper_corpus::{IndexCorpus, IndexCorpusDocument, IndexCorpusScan};
///
/// struct Snippets(Vec<(&'static str, &'static str)>);
///
/// impl IndexCorpus for Snippets {
///     fn scan(&self) -> IndexCorpusScan {
///         let documents = self.0.iter().map(|&(path, text)| IndexCorpusDocument {
///             path: path.into(),
///             content: text.to_owned(),
///             file_size_bytes: text.len() as u64,
///         });
///         IndexCorpusScan { documents: documents.collect(), ..Default::default() }
///     }
/// }
///
/// let corpus = Snippets(vec![("a.rs", "fn a() {}"), ("b.rs", "")]);
/// let mut sizes = Vec::new();
/// let report = corpus.process(|doc| doc.file_size_bytes, |size| sizes.push(size));
/// assert_eq!(sizes, [9, 0]);
/// assert_eq!(report.indexed_document_count, 2);
/// ```
pub trait IndexCorpus {
    /// Read the whole corpus into memory.
    ///
    /// Failures do not stop the scan. They are listed in
    /// [`IndexCorpusScan::skipped_documents`].
    ///
    /// ```
    /// use repo_reaper_corpus::{FileSystemIndexCorpus, IndexCorpus};
    ///
    /// let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("b.rs"), "second")?;
    /// std::fs::write(dir.path().join("a.rs"), "first")?;
    ///
    /// let scan = FileSystemIndexCorpus::new(dir.path(), Some(dir.path())).scan();
    /// let text: Vec<_> = scan.documents.iter().map(|doc| doc.content.as_str()).collect();
    /// assert_eq!(text, ["first", "second"]);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    fn scan(&self) -> IndexCorpusScan;

    /// Map documents independently and consume successful results in scan order.
    ///
    /// `map` may run on several threads at once. `consume` sees one result at a
    /// time. The default calls [`scan`](Self::scan) and runs both on the calling
    /// thread. Custom corpora can override this to avoid keeping the full source
    /// in memory.
    ///
    /// ```
    /// use repo_reaper_corpus::{FileSystemIndexCorpus, IndexCorpus};
    ///
    /// let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "one two")?;
    /// std::fs::write(dir.path().join("b.txt"), "three")?;
    ///
    /// let corpus = FileSystemIndexCorpus::new(dir.path(), Some(dir.path()));
    /// let mut words = Vec::new();
    /// let report = corpus.process(
    ///     |doc| doc.content.split_whitespace().count(),
    ///     |count| words.push(count),
    /// );
    /// assert_eq!(words, [2, 1]);
    /// assert_eq!(report.indexed_document_count, 2);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    fn process<T: Send>(
        &self,
        map: impl Fn(IndexCorpusDocument) -> T + Sync,
        mut consume: impl FnMut(T),
    ) -> IndexBuildReport
    where
        Self: Sized,
    {
        let scan = self.scan();
        let count = scan.indexed_document_count();
        for document in scan.documents {
            consume(map(document));
        }
        IndexBuildReport {
            indexed_document_count: count,
            skipped_documents: scan.skipped_documents,
        }
    }
}

/// The UTF-8 text files under a directory.
///
/// Files are ordered by index key, compared component by component. `.git` is
/// never entered and other hidden files are included. Inside a Git repository,
/// ignored files are left out and not reported as skipped. A `.gitignore`
/// outside a repository has no effect.
///
/// ```
/// use repo_reaper_corpus::{FileSystemIndexCorpus, IndexCorpus};
///
/// let dir = tempfile::tempdir()?;
/// std::fs::create_dir(dir.path().join(".git"))?;
/// std::fs::write(dir.path().join(".gitignore"), "*.log\n")?;
/// std::fs::write(dir.path().join("main.rs"), "fn main() {}")?;
/// std::fs::write(dir.path().join("build.log"), "ok")?;
///
/// let scan = FileSystemIndexCorpus::new(dir.path(), Some(dir.path())).scan();
/// let paths: Vec<_> = scan.documents.iter().map(|doc| doc.path.to_str()).collect();
/// assert_eq!(paths, [Some(".gitignore"), Some("main.rs")]);
/// assert_eq!(scan.skipped_document_count(), 0);
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct FileSystemIndexCorpus {
    root: PathBuf,
    drop_prefix: Option<PathBuf>,
    respect_gitignore: bool,
    excluded: Option<PathBuf>,
}

impl FileSystemIndexCorpus {
    /// Describe the files under `root`, following gitignore rules.
    ///
    /// `drop_prefix` is removed from the start of each index key. A path that does
    /// not start with it keeps its full form. Nothing is read until a scan, so a
    /// missing `root` shows up as a skipped document.
    ///
    /// ```
    /// use std::path::Path;
    /// use repo_reaper_corpus::{FileSystemIndexCorpus, IndexCorpus};
    ///
    /// let dir = tempfile::tempdir()?;
    /// let file = dir.path().join("lib.rs");
    /// std::fs::write(&file, "")?;
    ///
    /// let relative = FileSystemIndexCorpus::new(dir.path(), Some(dir.path())).scan();
    /// assert_eq!(relative.documents[0].path, Path::new("lib.rs"));
    ///
    /// let full = FileSystemIndexCorpus::new(dir.path(), None::<&Path>).scan();
    /// assert_eq!(full.documents[0].path, file);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn new(root: impl AsRef<Path>, drop_prefix: Option<impl AsRef<Path>>) -> Self {
        Self {
            root: root.as_ref().to_path_buf(),
            drop_prefix: drop_prefix.map(|path| path.as_ref().to_path_buf()),
            respect_gitignore: true,
            excluded: None,
        }
    }

    /// Set whether Git's ignore rules apply. They do by default.
    ///
    /// This covers `.gitignore`, `.git/info/exclude` and the user's global excludes
    /// file. `.git` itself is left out either way.
    ///
    /// ```
    /// use repo_reaper_corpus::{FileSystemIndexCorpus, IndexCorpus};
    ///
    /// let dir = tempfile::tempdir()?;
    /// std::fs::create_dir(dir.path().join(".git"))?;
    /// std::fs::write(dir.path().join(".gitignore"), "*.log\n")?;
    /// std::fs::write(dir.path().join("build.log"), "ok")?;
    ///
    /// let corpus = FileSystemIndexCorpus::new(dir.path(), Some(dir.path()));
    /// assert_eq!(corpus.scan().indexed_document_count(), 1);
    /// let all = corpus.with_respect_gitignore(false);
    /// assert_eq!(all.scan().indexed_document_count(), 2);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn with_respect_gitignore(mut self, respect_gitignore: bool) -> Self {
        self.respect_gitignore = respect_gitignore;
        self
    }

    /// Leave out one file or directory, such as the index's own output.
    ///
    /// `path` must be written the way the walk writes it, starting with the same
    /// `root`. It is compared as is, before any prefix is dropped. A second call
    /// replaces the first.
    ///
    /// ```
    /// use std::path::Path;
    /// use repo_reaper_corpus::{FileSystemIndexCorpus, IndexCorpus};
    ///
    /// let dir = tempfile::tempdir()?;
    /// let output = dir.path().join("index");
    /// std::fs::create_dir(&output)?;
    /// std::fs::write(output.join("terms"), "generated")?;
    /// std::fs::write(dir.path().join("lib.rs"), "fn lib() {}")?;
    ///
    /// let scan = FileSystemIndexCorpus::new(dir.path(), Some(dir.path()))
    ///     .excluding(output)
    ///     .scan();
    /// assert_eq!(scan.indexed_document_count(), 1);
    /// assert_eq!(scan.documents[0].path, Path::new("lib.rs"));
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn excluding(mut self, path: impl Into<PathBuf>) -> Self {
        self.excluded = Some(path.into());
        self
    }

    fn index_path<'a>(&self, path: &'a Path) -> &'a Path {
        self.drop_prefix
            .as_ref()
            .and_then(|prefix| path.strip_prefix(prefix).ok())
            .unwrap_or(path)
    }

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "rr.document.read", level = "debug", skip_all)
    )]
    fn read(path: &Path, key: &Path) -> Result<IndexCorpusDocument, SkippedDocument> {
        let content = read_source(path).map_err(|error| SkippedDocument {
            path: path.to_owned(),
            reason: IndexSkipReason::Read {
                kind: error.kind(),
                message: error.to_string(),
            },
        })?;
        Ok(IndexCorpusDocument {
            path: key.to_owned(),
            file_size_bytes: content.len() as u64,
            content,
        })
    }

    /// Map each readable file in parallel, or stop early.
    ///
    /// Visit each readable file with no ordering guarantee. Returning `None` from
    /// `map` cancels the scan and makes the whole call return `None`. Files that
    /// cannot be walked or read are left out without a report. Keep outputs small:
    /// only the source buffers are released as each worker advances to the next
    /// file.
    ///
    /// ```
    /// use repo_reaper_corpus::FileSystemIndexCorpus;
    ///
    /// let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "12")?;
    /// std::fs::write(dir.path().join("b.txt"), "30")?;
    /// let corpus = FileSystemIndexCorpus::new(dir.path(), Some(dir.path()));
    ///
    /// let numbers = corpus.try_map_files(|doc| doc.content.parse::<u32>().ok());
    /// assert_eq!(numbers.map(|all| all.iter().sum()), Some(42));
    ///
    /// std::fs::write(dir.path().join("c.txt"), "not a number")?;
    /// assert_eq!(corpus.try_map_files(|doc| doc.content.parse::<u32>().ok()), None);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn try_map_files<T: Send>(
        &self,
        map: impl Fn(IndexCorpusDocument) -> Option<T> + Sync,
    ) -> Option<Vec<T>> {
        self.try_collect_files(map)
    }

    /// Like [`try_map_files`](Self::try_map_files), but collect directly into
    /// any Rayon collection. For example, split files into two vectors without
    /// first storing a result for every file in a single vector.
    ///
    /// ```
    /// use rayon::iter::Either;
    /// use repo_reaper_corpus::FileSystemIndexCorpus;
    ///
    /// let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("empty"), "")?;
    /// std::fs::write(dir.path().join("note"), "hello")?;
    /// let corpus = FileSystemIndexCorpus::new(dir.path(), Some(dir.path()));
    /// let (empty, texts): (Vec<_>, Vec<_>) = corpus.try_collect_files(|doc| {
    ///     Some(if doc.content.is_empty() {
    ///         Either::Left(doc.path)
    ///     } else {
    ///         Either::Right(doc.content)
    ///     })
    /// }).unwrap();
    /// assert_eq!(empty, [std::path::Path::new("empty")]);
    /// assert_eq!(texts, ["hello"]);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn try_collect_files<T: Send, C: FromParallelIterator<T>>(
        &self,
        map: impl Fn(IndexCorpusDocument) -> Option<T> + Sync,
    ) -> Option<C> {
        with_files(
            &self.root,
            self.respect_gitignore,
            self.excluded.clone(),
            PathOrder::Unspecified,
            |entries| {
                entries
                    .par_bridge()
                    .filter_map(|entry| {
                        let path = entry.ok()?;
                        Self::read(&path, self.index_path(&path)).ok()
                    })
                    .map(&map)
                    .collect()
            },
        )
    }
}

impl IndexCorpus for FileSystemIndexCorpus {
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
        with_files(
            &self.root,
            self.respect_gitignore,
            self.excluded.clone(),
            PathOrder::Sorted,
            |entries| {
                let mut skipped_documents = Vec::new();
                let mut read_errors = Vec::new();
                let mut indexed_document_count = 0;
                let paths = entries.filter_map(|entry| match entry {
                    Ok(path) => Some(path),
                    Err(error) => {
                        skipped_documents.push(SkippedDocument {
                            path: error.path.unwrap_or_default(),
                            reason: IndexSkipReason::Walk {
                                message: error.message,
                            },
                        });
                        None
                    }
                });
                let read = |path: PathBuf| Self::read(&path, self.index_path(&path)).map(&map);
                let record = |result| match result {
                    Ok(value) => {
                        consume(value);
                        indexed_document_count += 1;
                    }
                    Err(error) => read_errors.push(error),
                };
                if self
                    .drop_prefix
                    .as_ref()
                    .is_some_and(|prefix| !self.root.starts_with(prefix))
                {
                    // A prefix below the root can change only a subset of the keys.
                    let mut paths: Vec<_> = paths.collect();
                    paths.sort_unstable_by(|a, b| self.index_path(a).cmp(self.index_path(b)));
                    ordered_map(paths.into_iter(), read, record);
                } else {
                    ordered_map(paths, read, record);
                }
                skipped_documents.append(&mut read_errors);
                IndexBuildReport {
                    indexed_document_count,
                    skipped_documents,
                }
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{FileSystemIndexCorpus, IndexCorpus};

    quickcheck::quickcheck! {
        fn batches_preserve_order_and_multiplicity(input: Vec<u16>) -> bool {
            let mut actual = Vec::new();
            let map = |n: u16| (!n.is_multiple_of(3)).then(|| n.to_string());
            super::ordered_map(input.iter().copied(), map, |value| actual.push(value));
            actual == input.into_iter().map(map).collect::<Vec<_>>()
        }

        fn unknown_length_batches_keep_order(input: Vec<u16>, divisor: u8) -> bool {
            let keep = |n: &u16| !n.is_multiple_of(u16::from(divisor).max(1));
            let mut output = Vec::new();
            super::ordered_map(input.iter().copied().filter(keep), |n| n, |n| output.push(n));
            output.into_iter().eq(input.into_iter().filter(keep))
        }
    }

    #[test]
    fn precomputed_keys_keep_component_order_and_prefix_fallbacks() {
        use std::{fs, path::Path};

        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let source = root.join("src");
        fs::create_dir_all(source.join("a")).unwrap();
        let names = ["z", "a-z.rs", "a/foo.rs", "a.rs", "a1", "ñ"];
        for name in names {
            fs::write(source.join(name), name).unwrap();
        }
        for prefix in [
            None,
            Some(source.as_path()),
            Some(source.join("a").as_path()),
            Some(root),
            Some(Path::new("unrelated")),
        ] {
            let scan = FileSystemIndexCorpus::new(&source, prefix).scan();
            let mut expected = names.map(|name| {
                let path = source.join(name);
                let key = prefix
                    .and_then(|prefix| path.strip_prefix(prefix).ok())
                    .unwrap_or(&path);
                (key.to_owned(), name.to_owned())
            });
            expected.sort_unstable();
            let actual: Vec<_> = scan
                .documents
                .into_iter()
                .map(|doc| (doc.path, doc.content))
                .collect();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn streaming_nested_paths_match_global_sort_and_cancel() {
        use std::{
            fs,
            sync::atomic::{AtomicUsize, Ordering::Relaxed},
        };

        use rayon::iter::Either;

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let mut expected = Vec::new();
        for name in ["z", "α", "a", "a-z", "a.z", "a0", ".hidden", "x/src"] {
            fs::create_dir_all(root.join(name)).unwrap();
            for n in (0..93).rev() {
                let relative = std::path::PathBuf::from(name).join(format!("v{n}"));
                fs::write(root.join(&relative), "text").unwrap();
                expected.push(relative);
            }
        }
        expected.sort_unstable();
        let corpus = FileSystemIndexCorpus::new(root, Some(root)).with_respect_gitignore(false);
        let scan = corpus.scan();
        assert!(scan.documents.iter().map(|doc| &doc.path).eq(&expected));
        // More than the entire bounded queue remains behind the first item.
        let visited = AtomicUsize::new(0);
        let result: Option<(Vec<_>, Vec<_>)> = corpus.try_collect_files(|_| {
            visited.fetch_add(1, Relaxed);
            None::<Either<(), ()>>
        });
        assert!(result.is_none());
        assert!(visited.into_inner() < expected.len());
    }

    #[test]
    fn scheduled_batches_preserve_order_skips_and_hidden_source() {
        let root = tempfile::tempdir().unwrap();
        let root = root.path();
        std::fs::create_dir(root.join(".git")).unwrap();
        std::fs::write(root.join(".git/HEAD"), "private metadata").unwrap();
        std::fs::write(root.join(".hidden"), "hidden").unwrap();
        for n in (0..131).rev() {
            let path = root.join(format!("file{n:03}"));
            if n % 17 == 0 {
                std::fs::write(path, [0xff]).unwrap();
            } else {
                std::fs::write(path, format!("data {n}")).unwrap();
            }
        }
        let corpus = FileSystemIndexCorpus::new(root, Some(root)).with_respect_gitignore(false);
        let build = |workers| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| {
                    let mut rows = Vec::new();
                    let report =
                        corpus.process(|doc| (doc.path, doc.content), |row| rows.push(row));
                    (rows, report)
                })
        };
        let serial = build(1);
        assert_eq!(serial, build(3));
        let (rows, report) = serial;
        assert_eq!(rows[0], (".hidden".into(), "hidden".into()));
        assert_eq!(rows.len(), 124);
        assert_eq!(report.indexed_document_count, rows.len());
        assert_eq!(report.skipped_document_count(), 8);
        assert!(rows.windows(2).all(|pair| pair[0].0 < pair[1].0));
        assert_eq!(report.skipped_documents[1].path, root.join("file017"));
    }

    #[test]
    fn scan_respects_gitignore_inside_git_repository_by_default() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join(".git")).unwrap();
        std::fs::write(root.path().join(".gitignore"), "node_modules/\n").unwrap();
        let workspace = root.path().join("workspace");
        std::fs::create_dir(&workspace).unwrap();
        std::fs::create_dir(workspace.join("src")).unwrap();
        std::fs::create_dir(workspace.join("node_modules")).unwrap();
        std::fs::write(workspace.join("src/lib.rs"), "pub fn indexed() {}").unwrap();
        std::fs::write(workspace.join("node_modules/dep.js"), "ignored").unwrap();

        let scan = FileSystemIndexCorpus::new(&workspace, None::<&std::path::Path>).scan();
        let paths = scan
            .documents
            .into_iter()
            .map(|document| document.path)
            .collect::<Vec<_>>();

        assert_eq!(paths, vec![workspace.join("src/lib.rs")]);
    }

    #[test]
    fn scan_can_opt_out_of_gitignore_filtering() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join(".git")).unwrap();
        std::fs::write(root.path().join(".gitignore"), "node_modules/\n").unwrap();
        let workspace = root.path().join("workspace");
        std::fs::create_dir(&workspace).unwrap();
        std::fs::create_dir(workspace.join("src")).unwrap();
        std::fs::create_dir(workspace.join("node_modules")).unwrap();
        std::fs::write(workspace.join("src/lib.rs"), "pub fn indexed() {}").unwrap();
        std::fs::write(workspace.join("node_modules/dep.js"), "indexed").unwrap();

        let scan = FileSystemIndexCorpus::new(&workspace, None::<&std::path::Path>)
            .with_respect_gitignore(false)
            .scan();
        let paths = scan
            .documents
            .into_iter()
            .map(|document| document.path)
            .collect::<Vec<_>>();

        assert_eq!(
            paths,
            vec![
                workspace.join("node_modules/dep.js"),
                workspace.join("src/lib.rs"),
            ]
        );
    }

    #[test]
    fn scan_ignores_gitignore_without_git_repository() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join(".gitignore"), "ignored.txt\n").unwrap();
        std::fs::write(root.path().join("ignored.txt"), "indexed").unwrap();

        let scan = FileSystemIndexCorpus::new(root.path(), None::<&std::path::Path>).scan();
        let paths = scan
            .documents
            .into_iter()
            .map(|document| document.path)
            .collect::<Vec<_>>();

        assert_eq!(
            paths,
            vec![
                root.path().join(".gitignore"),
                root.path().join("ignored.txt")
            ]
        );
    }
}
