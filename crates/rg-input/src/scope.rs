//! Scope one search to a file or to the regular files beneath a directory.

use std::{
    fs::File,
    path::{Component, Path, PathBuf},
};

use anyhow::{Context, Result, ensure};

/// The one file, or the directory tree, that a search may read.
///
/// The root is resolved once, in [`Scope::new`]. Paths are then exchanged
/// relative to [`Scope::prefix`], and [`Scope::read`] checks them again each time.
/// Paths with a `.git` component below the prefix are never in scope.
///
/// ```
/// use std::path::Path;
///
/// use repo_reaper_rg_input::Scope;
///
/// let dir = tempfile::tempdir()?;
/// std::fs::write(dir.path().join("a.txt"), "alpha")?;
/// std::fs::write(dir.path().join("b.txt"), "beta")?;
///
/// let tree = Scope::new(dir.path())?;
/// assert_eq!(tree.read(Path::new("b.txt"))?, "beta");
///
/// let single = Scope::new(&dir.path().join("a.txt"))?;
/// assert_eq!(single.read(Path::new("a.txt"))?, "alpha");
/// assert!(single.read(Path::new("b.txt")).is_err());
/// # Ok::<(), anyhow::Error>(())
/// ```
pub struct Scope {
    root: PathBuf,
    single: bool,
}

impl Scope {
    /// Resolve `path`, following symlinks, and use it as the search root.
    ///
    /// A relative `path` is resolved against the process working directory.
    ///
    /// # Errors
    ///
    /// Fails if `path` does not exist or is neither a regular file nor a directory.
    ///
    /// ```
    /// use repo_reaper_rg_input::Scope;
    ///
    /// let dir = tempfile::tempdir()?;
    /// std::fs::create_dir(dir.path().join("src"))?;
    ///
    /// let scope = Scope::new(&dir.path().join("src/../src"))?;
    /// assert_eq!(scope.root(), dir.path().canonicalize()?.join("src"));
    ///
    /// assert!(Scope::new(&dir.path().join("absent")).is_err());
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn new(path: &Path) -> Result<Self> {
        let root = path
            .canonicalize()
            .with_context(|| format!("invalid search root '{}'", path.display()))?;
        let single = root.is_file();
        ensure!(
            single || root.is_dir(),
            "invalid search root '{}': expected a file or directory",
            path.display()
        );
        Ok(Self { root, single })
    }

    /// Return the canonical absolute path of the file or directory searched.
    ///
    /// ```
    /// use repo_reaper_rg_input::Scope;
    ///
    /// let dir = tempfile::tempdir()?;
    /// let file = dir.path().join("a.txt");
    /// std::fs::write(&file, "alpha")?;
    ///
    /// let scope = Scope::new(&file)?;
    /// assert_eq!(scope.root(), file.canonicalize()?);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Return the canonical directory that relative paths start from.
    ///
    /// This is the root itself for a directory, and its parent for a single file.
    ///
    /// ```
    /// use repo_reaper_rg_input::Scope;
    ///
    /// let dir = tempfile::tempdir()?;
    /// let file = dir.path().join("a.txt");
    /// std::fs::write(&file, "alpha")?;
    ///
    /// let (tree, single) = (Scope::new(dir.path())?, Scope::new(&file)?);
    /// assert_eq!(tree.prefix(), tree.root());
    /// assert_eq!(single.prefix(), tree.root());
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn prefix(&self) -> &Path {
        if self.single {
            self.root.parent().expect("a regular file has a parent")
        } else {
            &self.root
        }
    }

    /// Strip [`Scope::prefix`] from a path that is already canonical.
    ///
    /// This only compares path components and never touches the filesystem. A path
    /// that is not canonical may be rejected, or accepted although it leads outside
    /// through a symlink. The root directory itself gives an empty path.
    ///
    /// # Errors
    ///
    /// Fails if the path is outside the scope, or has a `.git` or `..` component
    /// below the prefix. For a single file, every path but the root is outside.
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_rg_input::Scope;
    ///
    /// let dir = tempfile::tempdir()?;
    /// let scope = Scope::new(dir.path())?;
    ///
    /// let path = scope.root().join("src/lib.rs");
    /// assert_eq!(scope.relative(&path)?, Path::new("src/lib.rs"));
    ///
    /// assert!(scope.relative(&scope.root().join(".git/config")).is_err());
    /// assert!(scope.relative(Path::new("/elsewhere/lib.rs")).is_err());
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn relative(&self, canonical: &Path) -> Result<PathBuf> {
        self.checked_relative(canonical).map(Path::to_owned)
    }

    pub(super) fn checked_relative<'a>(&self, canonical: &'a Path) -> Result<&'a Path> {
        ensure!(
            if self.single {
                canonical == self.root
            } else {
                canonical.starts_with(&self.root)
            },
            "path is outside search scope"
        );
        let relative = canonical.strip_prefix(self.prefix())?;
        ensure!(
            relative
                .components()
                .all(|part| matches!(part, Component::Normal(s) if s != ".git")),
            "invalid source path"
        );
        Ok(relative)
    }

    /// Read a whole source file, given its path relative to [`Scope::prefix`].
    ///
    /// The path must be spelled as [`Scope::relative`] returns it for the file's
    /// canonical path. This is checked on every call, so a file or parent directory
    /// that has since been replaced by a symlink is rejected.
    ///
    /// # Errors
    ///
    /// Fails if the path is missing, out of scope or not canonical, or if it is not
    /// a regular file of UTF-8 text without NUL bytes.
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_rg_input::Scope;
    ///
    /// let dir = tempfile::tempdir()?;
    /// std::fs::create_dir(dir.path().join("src"))?;
    /// std::fs::write(dir.path().join("src/lib.rs"), "fn f() {}\n")?;
    /// let scope = Scope::new(dir.path())?;
    ///
    /// assert_eq!(scope.read(Path::new("src/lib.rs"))?, "fn f() {}\n");
    /// // The same file, but not its canonical spelling.
    /// assert!(scope.read(Path::new("src/../src/lib.rs")).is_err());
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn read(&self, relative: &Path) -> Result<String> {
        let file = self.open(relative)?;
        repo_reaper_fs_walk::read_regular_source(file)
            .with_context(|| format!("cannot read {}", relative.display()))
    }

    pub(super) fn open(&self, relative: &Path) -> Result<File> {
        let path = self.prefix().join(relative);
        self.open_path(&path, relative)
            .with_context(|| format!("cannot read {}", relative.display()))
    }

    #[cfg(target_os = "macos")]
    fn open_path(&self, path: &Path, relative: &Path) -> Result<File> {
        // A direct spelling must be canonical. Reject symlinked ancestors
        // at open, then compare the descriptor path before reading any bytes.
        ensure!(
            self.checked_relative(path)? == relative,
            "invalid source path"
        );
        let file = open_nofollow(path)?;
        ensure!(
            descriptor_path_is(&file, path) || still_names(path, &file)?,
            "source path changed during search"
        );
        Ok(file)
    }

    #[cfg(not(target_os = "macos"))]
    fn open_path(&self, path: &Path, relative: &Path) -> Result<File> {
        let canonical = path
            .canonicalize()
            .with_context(|| format!("cannot resolve {}", relative.display()))?;
        ensure!(
            self.checked_relative(&canonical)? == relative && canonical.is_file(),
            "source path changed during search"
        );
        Ok(File::open(&canonical)?)
    }
}

/// Open without following a symlink in any component of the path.
#[cfg(target_os = "macos")]
fn open_nofollow(path: &Path) -> std::io::Result<File> {
    use std::{fs::OpenOptions, os::unix::fs::OpenOptionsExt};

    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW_ANY | libc::O_NONBLOCK | libc::O_NOCTTY)
        .open(path)
}

/// `F_GETPATH` reports the name by which any process last looked up the
/// inode, or fails if that name is gone. A match is conclusive, but a
/// mismatch is not: the file may have another hard link.
#[cfg(target_os = "macos")]
fn descriptor_path_is(file: &File, path: &Path) -> bool {
    use std::{ffi::OsStr, os::unix::ffi::OsStrExt};

    rustix::fs::getpath(file)
        .is_ok_and(|actual| Path::new(OsStr::from_bytes(actual.as_bytes())) == path)
}

/// Settle a descriptor path mismatch without relying on the inode's cached
/// name. The path must still reach the same inode with no symlinks, and be
/// the canonical spelling rather than a case or normalization alias.
#[cfg(target_os = "macos")]
fn still_names(path: &Path, file: &File) -> Result<bool> {
    use std::os::unix::fs::MetadataExt;

    let expected = file.metadata()?;
    let current = open_nofollow(path)?.metadata()?;
    Ok(
        (current.dev(), current.ino()) == (expected.dev(), expected.ino())
            && path.canonicalize()? == path,
    )
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use std::{
        fs,
        os::unix::fs::symlink,
        sync::atomic::{AtomicBool, Ordering},
    };

    use super::*;

    #[test]
    fn hard_link_lookups_do_not_look_like_a_changed_path() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().canonicalize().unwrap();
        let (name, alias) = (root.join("name"), root.join("alias"));
        fs::write(&name, "data").unwrap();
        fs::hard_link(&name, &alias).unwrap();

        let file = open_nofollow(&name).unwrap();
        // Any process can change the descriptor path at any time, so do not
        // assert its value here.
        fs::metadata(&alias).unwrap();
        assert!(still_names(&name, &file).unwrap());

        // The descriptor may have no path once its last used name is gone.
        fs::remove_file(&alias).unwrap();
        assert!(still_names(&name, &file).unwrap());
    }

    #[test]
    fn hard_links_are_readable_while_another_name_is_in_use() {
        let tmp = tempfile::tempdir().unwrap();
        let scope = Scope::new(tmp.path()).unwrap();
        let alias = scope.root().join("alias");
        fs::write(scope.root().join("name"), "data").unwrap();
        fs::hard_link(scope.root().join("name"), &alias).unwrap();
        let done = AtomicBool::new(false);
        let failed = std::thread::scope(|threads| {
            threads.spawn(|| {
                while !done.load(Ordering::Relaxed) {
                    fs::metadata(&alias).unwrap();
                }
            });
            let failed = (0..2000)
                .filter(|_| scope.read(Path::new("name")).is_err())
                .count();
            done.store(true, Ordering::Relaxed);
            failed
        });
        assert_eq!(failed, 0);
    }

    #[test]
    fn mismatches_are_rejected_when_the_path_really_changed() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().canonicalize().unwrap();
        let (dir, old) = (root.join("dir"), root.join("old"));
        let name = dir.join("name");
        fs::create_dir(&dir).unwrap();
        fs::write(&name, "data").unwrap();
        fs::hard_link(&name, dir.join("alias")).unwrap();
        let file = open_nofollow(&name).unwrap();
        let rejects = || {
            assert!(!descriptor_path_is(&file, &name));
            assert!(!still_names(&name, &file).unwrap_or(false));
        };

        fs::rename(&dir, &old).unwrap();
        rejects();
        // The path reaches the same inode, but through a symlink.
        symlink(&old, &dir).unwrap();
        rejects();
        fs::remove_file(&dir).unwrap();
        fs::create_dir(&dir).unwrap();
        fs::write(&name, "data").unwrap();
        rejects();
    }

    #[test]
    fn hard_links_must_use_their_canonical_spelling() {
        let tmp = tempfile::tempdir().unwrap();
        let scope = Scope::new(tmp.path()).unwrap();
        fs::write(scope.root().join("name-é"), "data").unwrap();
        fs::hard_link(scope.root().join("name-é"), scope.root().join("alias")).unwrap();
        // Absent on a case-sensitive volume, an alias otherwise.
        for spelling in ["NAME-é", "name-e\u{301}", "ALIAS"] {
            assert!(scope.read(Path::new(spelling)).is_err(), "{spelling}");
        }
    }
}
