//! Validate externally supplied source ranges against a fixed search scope.
//! Accept line-oriented JSON events or NUL-delimited candidate filenames.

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
use repo_reaper_search_kernel::adjacent_lines;
pub use scope::Scope;
use verify::read_verified;

#[derive(Debug, PartialEq, Eq)]
pub struct Block {
    pub first_line: usize,
    pub start_byte: usize,
    pub content: String,
}

impl AsRef<str> for Block {
    fn as_ref(&self) -> &str {
        &self.content
    }
}

pub type Matches = BTreeMap<PathBuf, Vec<Block>>;

/// Exercise the production row merger and streaming reader in memory.
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub fn verify_rows<'a, const CHUNK: usize>(
    source: &[u8],
    rows: impl IntoIterator<Item = (usize, Option<usize>, &'a str, bool)>,
) -> Result<Vec<Block>> {
    ensure!(CHUNK > 0, "empty read window");
    let mut pending = Pending::default();
    for (line, byte, value, matched) in rows {
        pending.push(line, byte, value, matched)?;
    }
    verify::verified::<CHUNK>(source, source.len() as u64, &pending)
}

struct Row {
    first: usize,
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
        first: usize,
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
