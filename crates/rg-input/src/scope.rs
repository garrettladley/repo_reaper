//! Scope one search to a file or to the regular files beneath a directory.

use std::{
    fs::File,
    path::{Component, Path, PathBuf},
};

use anyhow::{Context, Result, ensure};

pub struct Scope {
    root: PathBuf,
    single: bool,
}

impl Scope {
    pub fn new(path: &Path) -> Result<Self> {
        let root = path.canonicalize().context("invalid search root")?;
        let single = root.is_file();
        ensure!(single || root.is_dir(), "expected a file or directory");
        Ok(Self { root, single })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn prefix(&self) -> &Path {
        if self.single {
            self.root.parent().expect("a regular file has a parent")
        } else {
            &self.root
        }
    }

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
