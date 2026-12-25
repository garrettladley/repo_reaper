//! Enumerate and read the documents that belong in an index.

use std::{
    io,
    path::{Path, PathBuf},
};

use rayon::prelude::*;
pub use repo_reaper_fs_walk::read_source;
use repo_reaper_fs_walk::{PathOrder, with_files};

/// Keep both the queue and the completed documents bounded. The indexed
/// drain preserves input order so the consumer alone assigns document IDs.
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

/// Stop scheduling new batches on the first error in input order.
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexCorpusDocument {
    pub path: PathBuf,
    pub content: String,
    pub file_size_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexCorpusScan {
    pub documents: Vec<IndexCorpusDocument>,
    pub skipped_documents: Vec<SkippedDocument>,
}

impl IndexCorpusScan {
    pub fn indexed_document_count(&self) -> usize {
        self.documents.len()
    }

    pub fn skipped_document_count(&self) -> usize {
        self.skipped_documents.len()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkippedDocument {
    pub path: PathBuf,
    pub reason: IndexSkipReason,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum IndexSkipReason {
    #[error("failed to walk corpus: {message}")]
    Walk { message: String },
    #[error("failed to read document: {kind:?}: {message}")]
    Read {
        kind: io::ErrorKind,
        message: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexBuildReport {
    pub indexed_document_count: usize,
    pub skipped_documents: Vec<SkippedDocument>,
}

impl IndexBuildReport {
    pub fn skipped_document_count(&self) -> usize {
        self.skipped_documents.len()
    }
}

pub trait IndexCorpus {
    fn scan(&self) -> IndexCorpusScan;

    /// Map documents independently and consume successful results in scan order.
    /// Custom corpora can override this to avoid keeping the full source in memory.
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

#[derive(Debug, Clone)]
pub struct FileSystemIndexCorpus {
    root: PathBuf,
    drop_prefix: Option<PathBuf>,
    respect_gitignore: bool,
    excluded: Option<PathBuf>,
}

impl FileSystemIndexCorpus {
    pub fn new(root: impl AsRef<Path>, drop_prefix: Option<impl AsRef<Path>>) -> Self {
        Self {
            root: root.as_ref().to_path_buf(),
            drop_prefix: drop_prefix.map(|path| path.as_ref().to_path_buf()),
            respect_gitignore: true,
            excluded: None,
        }
    }

    pub fn with_respect_gitignore(mut self, respect_gitignore: bool) -> Self {
        self.respect_gitignore = respect_gitignore;
        self
    }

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

    /// Visit each readable file with no ordering guarantee. Returning None
    /// cancels the scan. Keep outputs small: only the source buffers are
    /// released as each worker advances to the next file.
    pub fn try_map_files<T: Send>(
        &self,
        map: impl Fn(IndexCorpusDocument) -> Option<T> + Sync,
    ) -> Option<Vec<T>> {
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
        use std::fs;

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
        let actual = corpus.scan().documents.into_iter().map(|doc| doc.path);
        assert!(actual.eq(expected));
        // More than the entire bounded queue remains behind the first item.
        assert!(corpus.try_map_files::<()>(|_| None).is_none());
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
