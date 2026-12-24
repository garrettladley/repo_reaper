//! Scope one search to a file or to the regular files beneath a directory.

use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, ensure};

pub(crate) struct Scope {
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
        ensure!(
            canonical.starts_with(&self.root),
            "path is outside search scope"
        );
        let relative = canonical.strip_prefix(self.prefix())?;
        ensure!(
            relative
                .components()
                .all(|part| matches!(part, Component::Normal(s) if s != ".git")),
            "invalid source path"
        );
        Ok(relative.to_owned())
    }

    pub fn read(&self, relative: &Path) -> Result<String> {
        let path = self.prefix().join(relative);
        let canonical = path
            .canonicalize()
            .with_context(|| format!("cannot resolve {}", relative.display()))?;
        ensure!(
            self.relative(&canonical)? == relative && canonical.is_file(),
            "source path changed during search"
        );
        repo_reaper_index::corpus::read_source(&canonical)
            .with_context(|| format!("cannot read {}", relative.display()))
    }
}
