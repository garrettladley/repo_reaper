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
        use std::{
            fs::OpenOptions,
            os::unix::{ffi::OsStrExt, fs::OpenOptionsExt},
        };

        // A direct spelling must be canonical. Reject symlinked ancestors
        // at open, then compare the descriptor path before reading any bytes.
        ensure!(
            self.checked_relative(path)? == relative,
            "invalid source path"
        );
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW_ANY | libc::O_NONBLOCK | libc::O_NOCTTY)
            .open(path)?;
        let actual = rustix::fs::getpath(&file)?;
        ensure!(
            Path::new(std::ffi::OsStr::from_bytes(actual.as_bytes())) == path,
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
