//! Gitignore-aware file walking and text-only file reading.
//!
//! [`filesystem_files`] and [`files_excluding`] collect every path up front;
//! [`with_files`] processes paths while the walk is still running. All three
//! yield only regular files:
//!
//! - hidden files are included, but anything named `.git` below the root is not;
//! - symbolic links below the root are neither followed nor reported;
//! - ignore rules apply only inside a Git repository, and only the Git ones
//!   (`.gitignore`, `.git/info/exclude` and the global excludes file). A plain
//!   `.ignore` file has no effect.
//!
//! [`read_source`] and [`read_regular_source`] then load a file, rejecting
//! binary content.
//!
//! ```
//! use repo_reaper_fs_walk::{filesystem_files, read_source};
//!
//! let dir = tempfile::tempdir()?;
//! std::fs::write(dir.path().join("main.rs"), "fn main() {}")?;
//! std::fs::write(dir.path().join("logo.png"), b"\x89PNG\0")?;
//!
//! let sources: Vec<String> = filesystem_files(dir.path(), true)
//!     .into_iter()
//!     .filter_map(Result::ok)
//!     .filter_map(|path| read_source(&path).ok())
//!     .collect();
//! assert_eq!(sources, ["fn main() {}"]);
//! # Ok::<(), std::io::Error>(())
//! ```

mod source;

use std::path::{Path, PathBuf};

use ignore::WalkBuilder;
pub use source::{read_regular_source, read_source};

/// Collects every regular file under `root`, in no particular order.
///
/// Each path starts with `root` as given, so a relative root yields relative
/// paths. If `root` is itself a file, it is the only result. Unreadable
/// entries, including a missing `root`, appear as `Err` items and do not stop
/// the rest of the walk.
///
/// With `respect_gitignore`, files that Git ignores are left out, provided
/// they are inside a Git repository. See the [crate docs](crate) for the
/// other filtering rules.
///
/// ```
/// use repo_reaper_fs_walk::filesystem_files;
///
/// let dir = tempfile::tempdir()?;
/// let root = dir.path();
/// std::fs::create_dir(root.join(".git"))?;
/// std::fs::write(root.join(".gitignore"), "*.log\n")?;
/// std::fs::write(root.join("build.log"), "")?;
///
/// assert_eq!(filesystem_files(root, true), [Ok(root.join(".gitignore"))]);
/// assert_eq!(filesystem_files(root, false).len(), 2);
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn filesystem_files(root: &Path, respect_gitignore: bool) -> Vec<Result<PathBuf, WalkError>> {
    files_excluding(root, respect_gitignore, None)
}

/// Like [`filesystem_files`], but skips an entire output directory before
/// descending into it.
///
/// `excluded` must use the same path representation as `root`: paths are
/// compared as written, so an absolute `excluded` never matches under a
/// relative `root`. It may also name a single file. Excluding `root` itself has
/// no effect.
///
/// ```
/// use repo_reaper_fs_walk::files_excluding;
///
/// let dir = tempfile::tempdir()?;
/// let root = dir.path();
/// std::fs::create_dir(root.join("target"))?;
/// std::fs::write(root.join("target/out.rs"), "")?;
/// std::fs::write(root.join("lib.rs"), "")?;
///
/// let files = files_excluding(root, true, Some(root.join("target")));
/// assert_eq!(files, [Ok(root.join("lib.rs"))]);
/// # Ok::<(), std::io::Error>(())
/// ```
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

/// The order in which [`with_files`] yields paths.
///
/// ```
/// use repo_reaper_fs_walk::{PathOrder, with_files};
///
/// let dir = tempfile::tempdir()?;
/// let root = dir.path();
/// std::fs::create_dir(root.join("a"))?;
/// std::fs::write(root.join("a/x"), "")?;
/// std::fs::write(root.join("a-b"), "")?;
///
/// // As a plain string, "a-b" would sort before "a/x".
/// let paths: Vec<_> = with_files(root, true, None, PathOrder::Sorted, |files| {
///     files.filter_map(Result::ok).collect()
/// });
/// assert_eq!(paths, [root.join("a/x"), root.join("a-b")]);
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PathOrder {
    /// Ascending by path component, the same order as [`Path`]'s `Ord`.
    /// Each directory is read in full and sorted before its entries appear.
    Sorted,
    /// Whatever order the filesystem returns, which can vary between machines.
    Unspecified,
}

/// Calls `visit` once with an iterator over the files under `root`, and
/// returns its result.
///
/// This overlaps traversal with processing: when there are 96 or more items,
/// a background thread keeps walking while `visit` runs. That thread stays only
/// a few hundred items ahead, so a slow `visit` does not buffer the whole tree.
/// `visit` may return early; the thread is stopped and joined before this
/// function returns.
///
/// Files are selected as in [`files_excluding`]. `order` applies to the paths;
/// errors carry no position guarantee.
///
/// ```
/// use repo_reaper_fs_walk::{PathOrder, with_files};
///
/// let dir = tempfile::tempdir()?;
/// for name in ["c.rs", "a.rs", "b.rs"] {
///     std::fs::write(dir.path().join(name), "")?;
/// }
///
/// // Stop after two files; the rest of the walk is abandoned.
/// let first: Vec<_> = with_files(dir.path(), true, None, PathOrder::Sorted, |files| {
///     files.take(2).filter_map(Result::ok).collect()
/// });
/// assert_eq!(first, [dir.path().join("a.rs"), dir.path().join("b.rs")]);
/// # Ok::<(), std::io::Error>(())
/// ```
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
        // Borrow the receiver for the entire visit so early return always
        // disconnects it before joining the producer.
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

/// An entry the walk could not read.
///
/// ```
/// use repo_reaper_fs_walk::filesystem_files;
///
/// let dir = tempfile::tempdir()?;
/// let results = filesystem_files(&dir.path().join("missing"), true);
///
/// assert_eq!(results.len(), 1);
/// let error = results[0].as_ref().unwrap_err();
/// assert!(error.message.contains("missing"));
/// assert_eq!(error.path, None);
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalkError {
    /// The path that failed. The walks in this crate always leave it `None`;
    /// any path they know is in `message`.
    pub path: Option<PathBuf>,
    /// Human-readable description from the walker or operating system.
    pub message: String,
}
