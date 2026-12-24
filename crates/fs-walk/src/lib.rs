//! Gitignore-aware file walking.

use std::{
    fs, io,
    path::{Path, PathBuf},
};

use ignore::WalkBuilder;

/// Ranked search accepts UTF-8 text and excludes NUL-containing binary files.
pub fn read_source(path: &Path) -> io::Result<String> {
    let source = fs::read_to_string(path)?;
    if source.as_bytes().contains(&0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "binary file contains a NUL byte",
        ));
    }
    Ok(source)
}

pub fn filesystem_files(root: &Path, respect_gitignore: bool) -> Vec<Result<PathBuf, WalkError>> {
    files_excluding(root, respect_gitignore, None)
}

/// Skip an entire output directory before descending into it. The excluded
/// directory uses the same path representation as the root.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(name = "rr.walk", level = "info", skip_all, fields(respect_gitignore = respect_gitignore))
)]
pub fn files_excluding(
    root: &Path,
    respect_gitignore: bool,
    excluded: Option<PathBuf>,
) -> Vec<Result<PathBuf, WalkError>> {
    let mut builder = WalkBuilder::new(root);
    builder
        .hidden(false)
        .filter_entry(move |entry| {
            entry.file_name() != ".git" && excluded.as_deref() != Some(entry.path())
        })
        .ignore(false)
        .git_global(respect_gitignore)
        .git_ignore(respect_gitignore)
        .git_exclude(respect_gitignore)
        .require_git(true);

    builder
        .build()
        .filter_map(|entry| match entry {
            Ok(entry)
                if entry
                    .file_type()
                    .is_some_and(|file_type| file_type.is_file()) =>
            {
                Some(Ok(entry.path().to_path_buf()))
            }
            Ok(_) => None,
            Err(error) => Some(Err(WalkError {
                path: None,
                message: error.to_string(),
            })),
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalkError {
    pub path: Option<PathBuf>,
    pub message: String,
}
