//! Explicit whole-file candidates from `rg -l -0` and similar tools.

use std::{
    collections::BTreeSet,
    io::{BufRead, Read},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use repo_reaper_text_kernel::path_size;

use crate::Scope;

const MAX_PATH: usize = 64 * 1024;

/// Read NUL-terminated paths and return them relative to [`Scope::prefix`].
///
/// Resolve relative paths against the process directory, as for JSON input.
/// Check containment after following symlinks. Distinct spellings of one
/// canonical file share a single document and a single read.
///
/// Every path must exist, but this does not open it or check that it is a
/// regular file. [`Scope::read`] does both. The scope's own root directory
/// gives an empty path. Empty input gives an empty set.
///
/// # Errors
///
/// Fails if any path is empty, longer than 64 KiB, not UTF-8 or missing its
/// NUL, does not exist, or resolves outside `scope` or through `.git`.
///
/// ```
/// use std::path::Path;
///
/// use repo_reaper_rg_input::{Scope, read_paths};
///
/// let dir = tempfile::tempdir()?;
/// std::fs::create_dir(dir.path().join("src"))?;
/// std::fs::write(dir.path().join("src/lib.rs"), "")?;
/// std::fs::write(dir.path().join("build.rs"), "")?;
/// let scope = Scope::new(dir.path())?;
///
/// // As written by `rg -l -0`, plus a second spelling of build.rs.
/// let root = dir.path().display();
/// let input = format!("{root}/src/lib.rs\0{root}/build.rs\0{root}/src/../build.rs\0");
/// let paths = read_paths(input.as_bytes(), &scope)?;
/// assert!(paths.iter().eq([Path::new("build.rs"), Path::new("src/lib.rs")]));
///
/// // The last path must be terminated too.
/// assert!(read_paths(format!("{root}/build.rs").as_bytes(), &scope).is_err());
/// # Ok::<(), anyhow::Error>(())
/// ```
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(name = "rr.rg.paths", skip_all)
)]
pub fn read_paths(input: impl BufRead, scope: &Scope) -> Result<BTreeSet<PathBuf>> {
    resolve(records(input)?, scope)
}

fn resolve(raw: BTreeSet<String>, scope: &Scope) -> Result<BTreeSet<PathBuf>> {
    let verified: Vec<_> = raw
        .into_par_iter()
        .map(|name| {
            let path = Path::new(&name)
                .canonicalize()
                .context("invalid input path")?;
            let relative = scope.relative(&path)?;
            ensure!(relative.to_str().is_some(), "expected a UTF-8 source path");
            Ok(relative)
        })
        .collect();
    verified.into_iter().collect()
}

/// Build a value by reading every candidate through the supplied scope.
/// The builder must be repeatable and discard its work on a failed read.
/// For ordinary names, the checked read establishes canonical spelling as
/// well as containment. Resolve aliases and retry as a set on a mismatch.
///
/// `input` is as for [`read_paths`]. `build` gets the paths relative to
/// [`Scope::prefix`] and must read each one with [`Scope::read`]: on the first
/// call they may not have been checked against the filesystem. It runs at most
/// twice. Any error from the first call is dropped and causes the retry.
///
/// # Errors
///
/// Returns the error from the second `build` call, or the [`read_paths`] error
/// if the input is malformed or its paths cannot be resolved for the retry.
///
/// ```
/// use repo_reaper_rg_input::{Scope, try_load_paths};
///
/// let dir = tempfile::tempdir()?;
/// std::fs::write(dir.path().join("a.txt"), "alpha")?;
/// std::fs::write(dir.path().join("b.txt"), "beta")?;
/// let scope = Scope::new(dir.path())?;
///
/// let root = dir.path().display();
/// let input = format!("{root}/b.txt\0{root}/a.txt\0{root}/b.txt\0");
/// let sources = try_load_paths(input.as_bytes(), &scope, |paths, scope| {
///     paths.iter().map(|path| scope.read(path)).collect::<anyhow::Result<Vec<_>>>()
/// })?;
/// assert_eq!(sources, ["alpha", "beta"]);
/// # Ok::<(), anyhow::Error>(())
/// ```
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(name = "rr.rg.build_paths", skip_all)
)]
pub fn try_load_paths<T>(
    input: impl BufRead,
    scope: &Scope,
    build: impl Fn(BTreeSet<PathBuf>, &Scope) -> Result<T>,
) -> Result<T> {
    let raw = records(input)?;
    if let Ok(cwd) = std::env::current_dir()
        && let Some(paths) = raw.iter().map(|s| direct(s, &cwd, scope)).collect()
        && let Ok(value) = build(paths, scope)
    {
        return Ok(value);
    }
    build(resolve(raw, scope)?, scope)
}

pub(super) fn direct(raw: &str, cwd: &Path, scope: &Scope) -> Option<PathBuf> {
    let input = match raw.strip_prefix("./") {
        // In particular, ".//a" is relative even though "/a" is absolute.
        Some(part)
            if matches!(
                Path::new(part).components().next(),
                Some(std::path::Component::Normal(_))
            ) =>
        {
            part
        }
        Some(_) => return None,
        None => raw,
    };
    let path = cwd.join(input);
    let relative = scope.checked_relative(&path).ok()?;
    // Path equality normalizes redundant separators and trailing dots.
    // Let the platform resolver decide whether such names are valid.
    let normalized = relative.components().collect::<PathBuf>();
    (scope.prefix().join(&normalized).as_os_str() == path.as_os_str()).then_some(normalized)
}

fn records(mut input: impl BufRead) -> Result<BTreeSet<String>> {
    let mut paths = BTreeSet::new();
    let mut record = Vec::new();
    loop {
        record.clear();
        let len = input
            .by_ref()
            .take(MAX_PATH as u64 + 2)
            .read_until(0, &mut record)?;
        if len == 0 {
            return Ok(paths);
        }
        let n = path_size(&record, MAX_PATH)
            .context("expected nonempty NUL-terminated paths of at most 64 KiB")?;
        let path = std::str::from_utf8(&record[..n]).context("expected a UTF-8 input path")?;
        if !paths.contains(path) {
            paths.insert(path.to_owned());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::Cell, fs, io::BufReader};

    use super::*;

    #[test]
    fn shortcuts_keep_relative_spellings_relative() {
        let tmp = tempfile::tempdir().unwrap();
        let scope = Scope::new(tmp.path()).unwrap();
        let cwd = scope.prefix();
        for name in ["a/b", "./a/b"] {
            assert_eq!(direct(name, cwd, &scope).unwrap(), Path::new("a/b"));
        }
        for name in ["a/", "a/.", "a/../b", "./a//b", ".git/config", "../a"] {
            assert!(direct(name, cwd, &scope).is_none(), "{name}");
        }
        let ambiguous = format!("./{}", cwd.join("b").display());
        assert!(direct(&ambiguous, cwd, &scope).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn retry_resolves_aliases_once_and_keeps_only_complete_results() {
        let tmp = tempfile::tempdir().unwrap();
        let scope = Scope::new(tmp.path()).unwrap();
        let root = scope.root();
        fs::write(root.join("first"), "payload").unwrap();
        std::os::unix::fs::symlink("first", root.join("link")).unwrap();
        let attempts = Cell::new(0);
        let names = |input: &[&str]| {
            input
                .iter()
                .map(|name| format!("{}/{}\0", root.display(), name))
                .collect::<String>()
        };
        let load = |names: BTreeSet<PathBuf>, scope: &Scope| {
            attempts.set(attempts.get() + 1);
            names
                .into_iter()
                .map(|p| scope.read(&p))
                .collect::<Result<Vec<_>>>()
        };
        let simple = names(&["first", "first"]);
        assert_eq!(
            try_load_paths(simple.as_bytes(), &scope, load).unwrap(),
            ["payload"]
        );
        assert_eq!(attempts.get(), 1);
        attempts.set(0);
        let aliases = names(&["first", "link"]);
        assert_eq!(
            try_load_paths(aliases.as_bytes(), &scope, load).unwrap(),
            ["payload"]
        );
        assert_eq!(attempts.get(), 2);
        assert!(try_load_paths(names(&["first", "absent"]).as_bytes(), &scope, load).is_err());
        for spelling in ["first/", "first/.", "./first", "link", "link/.."] {
            let input = names(&["first", spelling]);
            let oracle = read_paths(input.as_bytes(), &scope).and_then(|p| load(p, &scope));
            let actual = try_load_paths(input.as_bytes(), &scope, load);
            assert_eq!(actual.ok(), oracle.ok(), "{spelling}");
        }
    }

    #[test]
    fn record_validation_is_bounded_and_does_not_trim_names() {
        let mut full = vec![b'x'; MAX_PATH];
        full.push(0);
        assert!(records(full.as_slice()).is_ok());
        full.insert(0, b'y');
        for invalid in [full.as_slice(), b"a\0\0", b"a", b"\0", b"\xff\0"] {
            assert!(records(invalid).is_err());
        }
        let text = b"b\0\nfile\t \0b\0";
        assert_eq!(
            records(BufReader::with_capacity(1, text.as_slice())).unwrap(),
            BTreeSet::from(["b".to_owned(), "\nfile\t ".to_owned()])
        );
        assert!(records(b"".as_slice()).unwrap().is_empty());
    }

    quickcheck::quickcheck! {
        fn input_order_and_chunk_boundaries_do_not_change_the_set(names:Vec<String>, capacity:u8)->bool {
            let mut data=Vec::new();
            let mut unique=BTreeSet::new();
            for name in names {
                if !name.is_empty() && name.len()<=MAX_PATH && !name.contains('\0') {
                    data.extend_from_slice(name.as_bytes());
                    data.push(0);
                    unique.insert(name);
                }
            }
            let input=BufReader::with_capacity(usize::from(capacity)+1,data.as_slice());
            records(input).is_ok_and(|paths|paths==unique)
        }
    }
}
