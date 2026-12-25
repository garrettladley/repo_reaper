//! Validate externally supplied source ranges against a fixed search scope.
//! Accept line-oriented JSON events or NUL-delimited candidate filenames.
//!
//! [`read`] takes the output of `rg --json` and returns the matching regions.
//! [`read_paths`] and [`try_load_paths`] take the output of `rg -l -0` and
//! yield whole files. All three resolve relative input paths against the
//! process working directory, reject paths outside a [`Scope`], and return
//! paths relative to [`Scope::prefix`].
//!
//! ```
//! use std::path::Path;
//!
//! use repo_reaper_rg_input::{Scope, read, read_paths};
//! use serde_json::json;
//!
//! let dir = tempfile::tempdir()?;
//! let file = dir.path().join("main.rs");
//! std::fs::write(&file, "fn main() {\n    run();\n}\n")?;
//! let scope = Scope::new(dir.path())?;
//!
//! // One event from `rg --json run`.
//! let event = json!({"type": "match", "data": {
//!     "path": {"text": file},
//!     "lines": {"text": "    run();\n"},
//!     "line_number": 2,
//!     "absolute_offset": 12,
//! }});
//! let matches = read(event.to_string().as_bytes(), &scope)?;
//! assert_eq!(matches[Path::new("main.rs")][0].content, "    run();\n");
//!
//! // The same file from `rg -l -0 run`.
//! let names = format!("{}\0", file.display());
//! let paths = read_paths(names.as_bytes(), &scope)?;
//! assert!(paths.iter().eq([Path::new("main.rs")]));
//! # Ok::<(), anyhow::Error>(())
//! ```

mod decode;
mod paths;
mod scope;
mod verify;
use std::{
    collections::BTreeMap,
    io::BufRead,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use decode::decode;
pub use paths::{read_paths, try_load_paths};
use rayon::prelude::*;
use repo_reaper_one_indexed::OneIndexed;
use repo_reaper_text_kernel::adjacent_lines;
pub use scope::Scope;
use verify::read_verified;

/// A run of whole, consecutive source lines with at least one matching line.
///
/// [`read`] joins supplied lines that overlap or touch, so two blocks of one
/// file always have at least one unsupplied line between them.
///
/// ```
/// use std::path::Path;
///
/// use repo_reaper_one_indexed::OneIndexed;
/// use repo_reaper_rg_input::{Block, Scope, read};
/// use serde_json::json;
///
/// let dir = tempfile::tempdir()?;
/// let file = dir.path().join("list.txt");
/// std::fs::write(&file, "one\ntwo\nthree\nfour\nfive")?;
/// let event = |kind, line, text| {
///     json!({"type": kind, "data": {
///         "path": {"text": file}, "line_number": line, "lines": {"text": text},
///     }})
/// };
/// let input = [
///     event("match", 2, "two\n"),
///     event("context", 3, "three\n"),
///     event("match", 5, "five"),
/// ]
/// .map(|event| format!("{event}\n"))
/// .concat();
///
/// let matches = read(input.as_bytes(), &Scope::new(dir.path())?)?;
/// assert_eq!(
///     matches[Path::new("list.txt")],
///     [
///         Block {
///             first_line: OneIndexed::new(2).unwrap(),
///             start_byte: 4,
///             content: "two\nthree\n".into(),
///         },
///         Block {
///             first_line: OneIndexed::new(5).unwrap(),
///             start_byte: 19,
///             content: "five".into(),
///         },
///     ]
/// );
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct Block {
    /// Source line where `content` starts.
    pub first_line: OneIndexed,
    /// 0-based byte offset of `content` in the file, always at a line start.
    pub start_byte: usize,
    /// Exact source text, line endings included. It ends with `\n` unless the
    /// block reaches the end of a file that has no final line feed.
    pub content: String,
}

/// Borrow the block's `content`.
impl AsRef<str> for Block {
    fn as_ref(&self) -> &str {
        &self.content
    }
}

/// Blocks by file, keyed by path relative to [`Scope::prefix`].
///
/// Every list is nonempty, in ascending line order, and free of overlaps.
pub type Matches = BTreeMap<PathBuf, Vec<Block>>;

/// Exercise the production row merger and streaming reader in memory.
///
/// Each row supplies the raw ripgrep `line_number`, an optional byte offset,
/// the exact text of one or more whole lines, and whether the row is a match
/// or context. Rows may come in any order and may overlap. `CHUNK` is the
/// number of bytes per read. It must not change the result.
///
/// Returns the blocks that [`read`] would build for one file.
///
/// # Errors
///
/// Fails if `CHUNK` or a line number is zero, a row's text is empty, a row
/// disagrees with `source`, or `source` contains a NUL byte or invalid UTF-8.
///
/// ```
/// use repo_reaper_one_indexed::OneIndexed;
/// use repo_reaper_rg_input::{Block, verify_rows};
///
/// let source = b"one\ntwo\nthree\nfour\n";
/// let rows = [
///     (3, None, "three\n", false),
///     (2, Some(4), "two\n", true),
/// ];
/// let blocks = verify_rows::<5>(source, rows)?;
/// assert_eq!(
///     blocks,
///     [Block {
///         first_line: OneIndexed::new(2).unwrap(),
///         start_byte: 4,
///         content: "two\nthree\n".into(),
///     }]
/// );
///
/// assert!(verify_rows::<5>(source, [(0, None, "one\n", true)]).is_err());
/// // Line 2 starts at byte 4, not 5.
/// assert!(verify_rows::<5>(source, [(2, Some(5), "two\n", true)]).is_err());
/// # Ok::<(), anyhow::Error>(())
/// ```
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub fn verify_rows<'a, const CHUNK: usize>(
    source: &[u8],
    rows: impl IntoIterator<Item = (usize, Option<usize>, &'a str, bool)>,
) -> Result<Vec<Block>> {
    ensure!(CHUNK > 0, "empty read window");
    let mut pending = Pending::default();
    for (line, byte, value, matched) in rows {
        let first = OneIndexed::new(line).context("invalid ripgrep line_number")?;
        pending.push(first, byte, value, matched)?;
    }
    verify::verified::<CHUNK>(source, source.len() as u64, &pending)
}

struct Row {
    first: OneIndexed,
    offset: Option<usize>,
    lines: usize,
    end: usize,
    matched: bool,
}

#[derive(Default)]
struct Pending {
    text: String,
    rows: Vec<Row>,
}

impl Pending {
    fn push(
        &mut self,
        first: OneIndexed,
        offset: Option<usize>,
        value: &str,
        matched: bool,
    ) -> Result<()> {
        ensure!(!value.is_empty(), "empty ripgrep lines");
        let lines = memchr::memchr_iter(b'\n', value.as_bytes()).count()
            + usize::from(!value.ends_with('\n'));
        let end = self.text.len() + value.len();
        // A separator here must also be a source line boundary. Only retire
        // an explicit byte offset if it is implied by the preceding run.
        let start = self.rows.iter().rev().nth(1).map_or(0, |prev| prev.end);
        if let Some(prev) = self.rows.last_mut()
            && self.text.ends_with('\n')
            && adjacent_lines(
                prev.first,
                prev.lines,
                prev.offset,
                prev.end - start,
                first,
                offset,
            )
        {
            prev.lines += lines;
            prev.end = end;
            prev.matched |= matched;
        } else {
            self.rows.push(Row {
                first,
                offset,
                lines,
                end,
                matched,
            });
        }
        self.text.push_str(value);
        Ok(())
    }

    fn append(&mut self, mut other: Self) {
        for row in &mut other.rows {
            row.end += self.text.len();
        }
        self.text.push_str(&other.text);
        self.rows.append(&mut other.rows);
    }
}

/// Read any number of concatenated ripgrep streams. Resolve paths relative
/// to the process working directory just as ripgrep does. Verify complete files
/// in parallel, retaining only the supplied regions for ranking.
///
/// `input` holds one `rg --json` event per line. `match` and `context` events
/// supply lines; `begin`, `end` and `summary` events are skipped. Different
/// spellings of one file share an entry. Context is kept only where it joins
/// a match, so a file with context alone is checked but left out of the result.
///
/// # Errors
///
/// One bad event or file fails the whole call. That covers malformed or
/// incomplete events, paths that do not resolve inside `scope` or that pass
/// through `.git`, files that are not regular NUL-free UTF-8 text, and line
/// numbers, offsets or text that disagree with the file as it is now.
///
/// ```
/// use std::path::Path;
///
/// use repo_reaper_rg_input::{Scope, read};
/// use serde_json::json;
///
/// let dir = tempfile::tempdir()?;
/// let file = dir.path().join("list.txt");
/// std::fs::write(&file, "one\ntwo\nthree\n")?;
/// let scope = Scope::new(dir.path())?;
/// let input = json!({"type": "match", "data": {
///     "path": {"text": file}, "line_number": 2, "lines": {"text": "two\n"},
/// }})
/// .to_string();
///
/// let matches = read(input.as_bytes(), &scope)?;
/// let block = &matches[Path::new("list.txt")][0];
/// assert_eq!((block.first_line.get(), block.start_byte), (2, 4));
/// assert_eq!(block.content, "two\n");
///
/// // The event is stale once line 2 has changed.
/// std::fs::write(&file, "one\n2\nthree\n")?;
/// assert!(read(input.as_bytes(), &scope).is_err());
/// # Ok::<(), anyhow::Error>(())
/// ```
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(name = "rr.rg.read", skip_all)
)]
pub fn read(mut input: impl BufRead, scope: &Scope) -> Result<Matches> {
    let (number, pending) = decode(&mut input)?;
    #[cfg(not(feature = "tracing"))]
    let _ = number;
    let matches = resolve(pending, scope)?;
    #[cfg(feature = "tracing")]
    tracing::info!(
        files = matches.len(),
        events = number,
        "validated ripgrep input"
    );
    Ok(matches)
}

fn merge<K: Ord>(map: &mut BTreeMap<K, Pending>, key: K, rows: Pending) {
    use std::collections::btree_map::Entry;
    match map.entry(key) {
        Entry::Vacant(slot) => {
            slot.insert(rows);
        }
        Entry::Occupied(mut slot) => slot.get_mut().append(rows),
    }
}

fn map_paths<K: Send, T: Send>(
    files: BTreeMap<K, Pending>,
    f: impl Fn((K, Pending)) -> Result<T> + Sync + Send,
) -> Result<Vec<T>> {
    if files.len() < 8 {
        return files.into_iter().map(f).collect();
    }
    // Keep error selection deterministic even when several paths are stale.
    let rows: Vec<_> = files.into_par_iter().map(f).collect();
    rows.into_iter().collect()
}

// Borrow the input until every checked read succeeds. Duplicate spellings
// must be merged before verification so context from one spelling can
// extend a matching region from the other.
fn direct_matches(pending: &BTreeMap<String, Pending>, scope: &Scope) -> Option<Matches> {
    let cwd = std::env::current_dir().ok()?;
    let groups = pending
        .par_iter()
        .map(|(raw, rows)| {
            let path = paths::direct(raw, &cwd, scope)?;
            let blocks = read_verified(scope, &path, rows).ok()?;
            Some((path, blocks))
        })
        .collect::<Option<Vec<_>>>()?;
    let mut result = groups.into_iter().collect::<Matches>();
    if result.len() != pending.len() {
        return None;
    }
    result.retain(|_, blocks| !blocks.is_empty());
    Some(result)
}

#[cfg_attr(
    feature = "tracing",
    tracing::instrument(name = "rr.rg.verify", skip_all, fields(paths = pending.len()))
)]
fn resolve(pending: BTreeMap<String, Pending>, scope: &Scope) -> Result<Matches> {
    if pending.len() >= 8
        && let Some(direct) = direct_matches(&pending, scope)
    {
        return Ok(direct);
    }
    let paths = map_paths(pending, |(raw, rows)| {
        let canonical = Path::new(&raw)
            .canonicalize()
            .context("invalid ripgrep path")?;
        let relative = scope.relative(&canonical)?;
        Ok((relative, rows))
    })?;
    let mut files: BTreeMap<PathBuf, Pending> = BTreeMap::new();
    for (key, rows) in paths {
        // Different spellings of the same file share one validation pass.
        merge(&mut files, key, rows);
    }
    let validated = map_paths(files, |(path, rows)| {
        let blocks = read_verified(scope, &path, &rows)?;
        Ok((path, blocks))
    })?;
    let mut matches = Matches::new();
    for (path, blocks) in validated {
        if !blocks.is_empty() {
            matches.insert(path, blocks);
        }
    }
    Ok(matches)
}

#[cfg(test)]
mod tests;
