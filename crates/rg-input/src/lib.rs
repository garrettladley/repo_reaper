//! Validate externally supplied source ranges against a fixed search scope.
//! Accept line-oriented JSON events or NUL-delimited candidate filenames.

mod decode;
mod paths;
mod scope;

use std::{
    collections::BTreeMap,
    io::BufRead,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use decode::decode;
pub use paths::{read_paths, try_load_paths};
use rayon::prelude::*;
use repo_reaper_search_kernel::{adjacent_lines, checked_line_range};
pub use scope::Scope;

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

#[derive(Clone, Copy, Debug)]
struct Span {
    lo: usize,
    hi: usize,
    matched: bool,
}

/// Merge only overlapping or touching intervals. A free-standing context
/// region cannot turn into a candidate by itself.
fn coalesce(spans: &mut [Span]) -> impl Iterator<Item = Span> + '_ {
    spans.sort_unstable_by_key(|s| s.lo);
    let mut rows = spans.iter().copied().peekable();
    std::iter::from_fn(move || {
        let mut current = rows.next()?;
        while let Some(next) = rows.next_if(|s| s.lo <= current.hi) {
            current.hi = current.hi.max(next.hi);
            current.matched |= next.matched;
        }
        Some(current)
    })
    .filter(|s| s.matched)
}

fn verified(source: &str, Pending { text, rows }: &Pending) -> Result<Vec<Block>> {
    let mut bounds = vec![0];
    bounds.extend(memchr::memchr_iter(b'\n', source.as_bytes()).map(|n| n + 1));
    if bounds.last() != Some(&source.len()) {
        bounds.push(source.len());
    }
    let mut spans = Vec::with_capacity(rows.len());
    let mut start_byte = 0;
    for row in rows {
        let value = &text[start_byte..row.end];
        start_byte = row.end;
        let (lo, hi) = checked_line_range(row.first, row.lines, bounds.len() - 1)
            .context("ripgrep line range is outside the current source")?;
        let start = bounds[lo];
        ensure!(
            row.offset.is_none_or(|offset| offset == start) && &source[start..bounds[hi]] == value,
            "ripgrep coordinates or text do not match current source"
        );
        spans.push(Span {
            lo,
            hi,
            matched: row.matched,
        });
    }
    Ok(coalesce(&mut spans)
        .map(|s| Block {
            first_line: s.lo + 1,
            start_byte: bounds[s.lo],
            content: source[bounds[s.lo]..bounds[s.hi]].to_owned(),
        })
        .collect())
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
            let source = scope.read(&path).ok()?;
            let blocks = verified(&source, rows).ok()?;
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
        let blocks = verified(&scope.read(&path)?, &rows)?;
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
