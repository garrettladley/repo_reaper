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
    walk(root, respect_gitignore, excluded, false).collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PathOrder {
    Sorted,
    Unspecified,
}

/// Overlap traversal with processing. Borrow the receiver for the entire
/// visit so early return always disconnects it before joining the producer.
pub fn with_files<T>(
    root: &Path,
    respect_gitignore: bool,
    excluded: Option<PathBuf>,
    order: PathOrder,
    visit: impl FnOnce(&mut (dyn Iterator<Item = Result<PathBuf, WalkError>> + Send)) -> T,
) -> T {
    const GROUP: usize = 96;
    let mut paths = stream(root, respect_gitignore, excluded.clone(), order);
    let first: Vec<_> = paths.by_ref().take(GROUP).collect();
    if first.len() < GROUP {
        return visit(&mut first.into_iter());
    }
    std::thread::scope(|scope| {
        let (sender, receiver) = std::sync::mpsc::sync_channel(2);
        let started = std::thread::Builder::new()
            .name("rr-walk".into())
            .spawn_scoped(scope, move || {
                loop {
                    let next: Vec<_> = paths.by_ref().take(GROUP).collect();
                    if next.is_empty() || sender.send(next).is_err() {
                        break;
                    }
                }
            });
        if started.is_err() {
            return visit(&mut stream(root, respect_gitignore, excluded, order));
        }
        visit(&mut first.into_iter().chain(receiver.into_iter().flatten()))
    })
}

fn stream(
    root: &Path,
    respect_gitignore: bool,
    excluded: Option<PathBuf>,
    order: PathOrder,
) -> impl Iterator<Item = Result<PathBuf, WalkError>> + use<> {
    let mut paths = walk(
        root,
        respect_gitignore,
        excluded,
        order == PathOrder::Sorted,
    );
    #[cfg(feature = "tracing")]
    let span = tracing::info_span!("rr.walk", respect_gitignore);
    std::iter::from_fn(move || {
        #[cfg(feature = "tracing")]
        let _entered = span.enter();
        paths.next()
    })
}

fn walk(
    root: &Path,
    respect_gitignore: bool,
    excluded: Option<PathBuf>,
    sorted: bool,
) -> impl Iterator<Item = Result<PathBuf, WalkError>> + use<> {
    let mut builder = WalkBuilder::new(root);
    // Sorting siblings before descending gives component order over
    // every regular path, including prefixes such as a/x before a-b.
    if sorted {
        builder.sort_by_file_name(std::ffi::OsStr::cmp);
    }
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

    builder.build().filter_map(|entry| match entry {
        Ok(entry)
            if entry
                .file_type()
                .is_some_and(|file_type| file_type.is_file()) =>
        {
            Some(Ok(entry.into_path()))
        }
        Ok(_) => None,
        Err(error) => Some(Err(WalkError {
            path: None,
            message: error.to_string(),
        })),
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalkError {
    pub path: Option<PathBuf>,
    pub message: String,
}
