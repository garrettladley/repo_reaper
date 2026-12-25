use std::{
    fs,
    path::{Path, PathBuf},
};

use repo_reaper_fs_walk::{PathOrder, with_files};

/// One document's path and full text.
///
/// ```
/// use repo_reaper_regex_search::{CorpusDocument, FileSystemCorpus, RegexCorpus};
///
/// # let dir = tempfile::tempdir()?;
/// let path = dir.path().join("a.txt");
/// std::fs::write(&path, "hello")?;
/// let documents = FileSystemCorpus::new(dir.path()).documents();
/// assert_eq!(documents, [CorpusDocument { path, content: "hello".into() }]);
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorpusDocument {
    /// Identifies the document. [`RegexCorpus::read_document`] takes this value.
    pub path: PathBuf,
    /// The complete UTF-8 text.
    pub content: String,
}

/// Source of the documents a [`TrigramIndex`](crate::TrigramIndex) covers.
///
/// The index reads every document once to build, then reads candidates again to
/// verify them. Each path must appear only once.
///
/// ```
/// use std::{collections::BTreeMap, path::{Path, PathBuf}};
/// use repo_reaper_regex_search::{CorpusDocument, RegexCorpus, TrigramIndex};
///
/// struct Memory(BTreeMap<PathBuf, String>);
///
/// impl RegexCorpus for Memory {
///     fn documents(&self) -> Vec<CorpusDocument> {
///         self.0
///             .iter()
///             .map(|(path, content)| CorpusDocument { path: path.clone(), content: content.clone() })
///             .collect()
///     }
///
///     fn read_document(&self, path: &Path) -> Option<String> {
///         self.0.get(path).cloned()
///     }
/// }
///
/// let index = TrigramIndex::with_corpus(Memory([("a".into(), "needle".into())].into()));
/// assert_eq!(index.search_literal("needle").matches[0].byte_range, 0..6);
/// ```
pub trait RegexCorpus {
    /// Returns every document, in any order.
    ///
    /// ```
    /// use repo_reaper_regex_search::{FileSystemCorpus, RegexCorpus};
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "first")?;
    /// std::fs::write(dir.path().join("b.txt"), "second")?;
    /// let documents = FileSystemCorpus::new(dir.path()).documents();
    /// let texts: Vec<_> = documents.iter().map(|doc| doc.content.as_str()).collect();
    /// assert_eq!(texts, ["first", "second"]);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    fn documents(&self) -> Vec<CorpusDocument>;

    /// Passes each document to `visit` in path order.
    ///
    /// The default collects [`documents`](Self::documents) and sorts them. Override
    /// it to avoid holding the whole corpus in memory, as [`FileSystemCorpus`] does.
    ///
    /// ```
    /// # use std::{collections::BTreeMap, path::{Path, PathBuf}};
    /// # use repo_reaper_regex_search::{CorpusDocument, RegexCorpus};
    /// # struct Memory(BTreeMap<PathBuf, String>);
    /// # impl RegexCorpus for Memory {
    /// #     fn documents(&self) -> Vec<CorpusDocument> {
    /// #         self.0
    /// #             .iter()
    /// #             .map(|(path, content)| CorpusDocument { path: path.clone(), content: content.clone() })
    /// #             .collect()
    /// #     }
    /// #     fn read_document(&self, path: &Path) -> Option<String> {
    /// #         self.0.get(path).cloned()
    /// #     }
    /// # }
    /// let corpus = Memory([("b".into(), "2".into()), ("a".into(), "1".into())].into());
    /// let mut paths = Vec::new();
    /// corpus.visit_documents(|doc| paths.push(doc.path));
    /// assert_eq!(paths, [Path::new("a"), Path::new("b")]);
    /// ```
    fn visit_documents(&self, mut visit: impl FnMut(CorpusDocument))
    where
        Self: Sized,
    {
        let mut docs = self.documents();
        docs.sort_by(|a, b| a.path.cmp(&b.path));
        docs.into_iter().for_each(&mut visit);
    }
    /// Returns the current text of one document, or `None` if it is gone or
    /// unreadable. Searches skip a candidate that returns `None`.
    ///
    /// ```
    /// use repo_reaper_regex_search::{FileSystemCorpus, RegexCorpus};
    ///
    /// # let dir = tempfile::tempdir()?;
    /// let path = dir.path().join("a.txt");
    /// std::fs::write(&path, "hello")?;
    /// let corpus = FileSystemCorpus::new(dir.path());
    /// assert_eq!(corpus.read_document(&path).as_deref(), Some("hello"));
    /// assert_eq!(corpus.read_document(&dir.path().join("missing")), None);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    fn read_document(&self, path: &Path) -> Option<String>;
}

/// The UTF-8 files under a directory.
///
/// Hidden files are included and `.git` is not. Unreadable and non-UTF-8 files
/// are left out without an error.
///
/// ```
/// use repo_reaper_regex_search::{FileSystemCorpus, RegexCorpus};
///
/// # let dir = tempfile::tempdir()?;
/// std::fs::write(dir.path().join("text.txt"), "kept")?;
/// std::fs::write(dir.path().join("image.bin"), [0xff, 0xfe])?;
/// let documents = FileSystemCorpus::new(dir.path()).documents();
/// assert_eq!(documents.len(), 1);
/// assert_eq!(documents[0].path, dir.path().join("text.txt"));
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct FileSystemCorpus {
    root: PathBuf,
    respect_gitignore: bool,
}

impl FileSystemCorpus {
    /// Covers the files under `root`, honoring gitignore rules. Reads nothing yet.
    ///
    /// Document paths start with `root` as given, so a relative root gives relative
    /// paths.
    ///
    /// ```
    /// use repo_reaper_regex_search::{FileSystemCorpus, RegexCorpus};
    ///
    /// # let dir = tempfile::tempdir()?;
    /// let corpus = FileSystemCorpus::new(dir.path());
    /// assert!(corpus.documents().is_empty());
    ///
    /// std::fs::write(dir.path().join("a.txt"), "added later")?;
    /// assert_eq!(corpus.documents().len(), 1);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            respect_gitignore: true,
        }
    }

    /// Sets whether gitignore rules exclude files. They do by default, but only
    /// inside a Git repository.
    ///
    /// ```
    /// use repo_reaper_regex_search::{FileSystemCorpus, RegexCorpus};
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::create_dir(dir.path().join(".git"))?;
    /// std::fs::write(dir.path().join(".gitignore"), "*.log\n")?;
    /// std::fs::write(dir.path().join("a.log"), "ignored")?;
    ///
    /// let corpus = FileSystemCorpus::new(dir.path());
    /// assert_eq!(corpus.documents().len(), 1); // .gitignore itself
    /// assert_eq!(corpus.with_respect_gitignore(false).documents().len(), 2);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn with_respect_gitignore(mut self, respect_gitignore: bool) -> Self {
        self.respect_gitignore = respect_gitignore;
        self
    }
}

impl RegexCorpus for FileSystemCorpus {
    fn documents(&self) -> Vec<CorpusDocument> {
        let mut docs = Vec::new();
        self.visit_documents(|doc| docs.push(doc));
        docs
    }

    fn visit_documents(&self, mut visit: impl FnMut(CorpusDocument)) {
        with_files(
            &self.root,
            self.respect_gitignore,
            None,
            PathOrder::Sorted,
            |entries| {
                for path in entries.filter_map(Result::ok) {
                    if let Some(content) = self.read_document(&path) {
                        visit(CorpusDocument { path, content });
                    }
                }
            },
        )
    }

    fn read_document(&self, path: &Path) -> Option<String> {
        fs::read_to_string(path).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::{FileSystemCorpus, RegexCorpus};

    #[test]
    fn documents_respect_gitignore_inside_git_repository_by_default() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join(".git")).unwrap();
        std::fs::write(root.path().join(".gitignore"), "node_modules/\n").unwrap();
        let workspace = root.path().join("workspace");
        std::fs::create_dir(&workspace).unwrap();
        std::fs::create_dir(workspace.join("src")).unwrap();
        std::fs::create_dir(workspace.join("node_modules")).unwrap();
        std::fs::write(workspace.join("src/lib.rs"), "pub fn indexed() {}").unwrap();
        std::fs::write(workspace.join("node_modules/dep.js"), "ignored").unwrap();

        let paths = FileSystemCorpus::new(&workspace)
            .documents()
            .into_iter()
            .map(|document| document.path)
            .collect::<Vec<_>>();

        assert_eq!(paths, vec![workspace.join("src/lib.rs")]);
    }

    #[test]
    fn documents_can_opt_out_of_gitignore_filtering() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join(".git")).unwrap();
        std::fs::write(root.path().join(".gitignore"), "node_modules/\n").unwrap();
        let workspace = root.path().join("workspace");
        std::fs::create_dir(&workspace).unwrap();
        std::fs::create_dir(workspace.join("src")).unwrap();
        std::fs::create_dir(workspace.join("node_modules")).unwrap();
        std::fs::write(workspace.join("src/lib.rs"), "pub fn indexed() {}").unwrap();
        std::fs::write(workspace.join("node_modules/dep.js"), "indexed").unwrap();

        let paths = FileSystemCorpus::new(&workspace)
            .with_respect_gitignore(false)
            .documents()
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
}
