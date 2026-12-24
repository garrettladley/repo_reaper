use std::{
    io,
    path::{Path, PathBuf},
};

use rayon::prelude::*;
use repo_reaper_fs_walk::files_excluding;
pub use repo_reaper_fs_walk::read_source;

use crate::IndexBuildReport;

/// Keep both the queue and the completed documents bounded. The indexed
/// drain preserves input order so the consumer alone assigns document IDs.
pub(crate) fn ordered_map<T: Send, U: Send>(
    mut input: impl ExactSizeIterator<Item = T>,
    map: impl Fn(T) -> U + Sync,
    mut consume: impl FnMut(U),
) {
    if input.len() <= 1 || rayon::current_num_threads() == 1 {
        return input.map(map).for_each(consume);
    }
    let size = (rayon::current_num_threads() * 8).min(64).min(input.len());
    let mut work = Vec::with_capacity(size);
    let mut results = Vec::with_capacity(size);
    while input.len() != 0 {
        work.extend(input.by_ref().take(size));
        work.par_drain(..).map(&map).collect_into_vec(&mut results);
        results.drain(..).for_each(&mut consume);
    }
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
        files_excluding(&self.root, self.respect_gitignore, self.excluded.clone())
            .into_par_iter()
            .filter_map(|entry| {
                let path = entry.ok()?;
                Self::read(&path, self.index_path(&path)).ok()
            })
            .map(&map)
            .collect()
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
        let mut entries =
            files_excluding(&self.root, self.respect_gitignore, self.excluded.clone());
        let mut paths = Vec::with_capacity(entries.len());
        let mut skipped_documents = Vec::new();
        // Compute the relative key once and borrow it from the original path
        // through sorting. Only successfully read sources need an owned key.
        for entry in &mut entries {
            match entry {
                Ok(path) => paths.push((path.as_path(), self.index_path(path))),
                Err(error) => skipped_documents.push(SkippedDocument {
                    path: error.path.take().unwrap_or_default(),
                    reason: IndexSkipReason::Walk {
                        message: std::mem::take(&mut error.message),
                    },
                }),
            }
        }
        paths.sort_unstable_by_key(|&(_, key)| key);

        let mut indexed_document_count = 0;
        ordered_map(
            paths.into_iter(),
            |(path, key)| Self::read(path, key).map(&map),
            |result| match result {
                Ok(value) => {
                    consume(value);
                    indexed_document_count += 1;
                }
                Err(error) => skipped_documents.push(error),
            },
        );
        IndexBuildReport {
            indexed_document_count,
            skipped_documents,
        }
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
