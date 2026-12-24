//! Validate externally supplied source ranges against a fixed search scope.
//! Syntax is line-oriented JSON. Source coordinates are independent of event order.

mod scope;

use std::{
    collections::BTreeMap,
    io::BufRead,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use repo_reaper_search_kernel::checked_line_range;
pub use scope::Scope;
use serde::Deserialize;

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

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    Begin,
    Match,
    Context,
    End,
    Summary,
}

#[derive(Deserialize)]
struct Field {
    text: Option<String>,
    bytes: Option<String>,
}

impl Field {
    fn unicode(self) -> Result<String> {
        match (self.text, self.bytes) {
            (Some(text), None) => Ok(text),
            (None, Some(data)) => Ok(String::from_utf8(STANDARD.decode(data)?)?),
            _ => bail!("expected exactly one text or bytes field"),
        }
    }
}

#[derive(Deserialize)]
struct Data {
    path: Option<Field>,
    lines: Option<Field>,
    line_number: Option<usize>,
    absolute_offset: Option<usize>,
}

#[derive(Deserialize)]
struct Event {
    #[serde(rename = "type")]
    kind: Kind,
    data: Data,
}

struct Row {
    first: usize,
    offset: Option<usize>,
    text: String,
    matched: bool,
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

fn verified(source: &str, rows: Vec<Row>) -> Result<Vec<Block>> {
    let mut bounds = vec![0];
    bounds.extend(source.match_indices('\n').map(|(n, _)| n + 1));
    if bounds.last() != Some(&source.len()) {
        bounds.push(source.len());
    }
    let mut spans = Vec::with_capacity(rows.len());
    for row in rows {
        let lines = row.text.split_inclusive('\n').count();
        let (lo, hi) = checked_line_range(row.first, lines, bounds.len() - 1)
            .context("ripgrep line range is outside the current source")?;
        let start = bounds[lo];
        ensure!(
            row.offset.is_none_or(|offset| offset == start)
                && source[start..bounds[hi]] == row.text,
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
/// to the process working directory just as ripgrep does. Verify one complete
/// file at a time, retaining only the supplied regions for ranking.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(name = "rr.rg.read", skip_all)
)]
pub fn read(mut input: impl BufRead, scope: &Scope) -> Result<Matches> {
    let mut pending: BTreeMap<PathBuf, Vec<Row>> = BTreeMap::new();
    let mut last: Option<(String, PathBuf)> = None;
    let mut buffer = String::new();
    let mut number = 0;
    loop {
        buffer.clear();
        if input.read_line(&mut buffer)? == 0 {
            break;
        }
        number += 1;
        let Event { kind, data } = serde_json::from_str(&buffer)
            .with_context(|| format!("invalid ripgrep JSON at event {number}"))?;
        let matched = match kind {
            Kind::Begin | Kind::End | Kind::Summary => continue,
            Kind::Match => true,
            Kind::Context => false,
        };
        let raw = data.path.context("missing ripgrep path")?.unicode()?;
        if last.as_ref().is_none_or(|(seen, _)| seen != &raw) {
            let canonical = Path::new(&raw)
                .canonicalize()
                .context("invalid ripgrep path")?;
            let relative = scope.relative(&canonical)?;
            ensure!(canonical.is_file(), "expected a regular file");
            last = Some((raw, relative));
        }
        let path = &last.as_ref().expect("resolved path").1;
        let row = Row {
            first: data.line_number.context("missing ripgrep line_number")?,
            offset: data.absolute_offset,
            text: data.lines.context("missing ripgrep lines")?.unicode()?,
            matched,
        };
        if let Some(rows) = pending.get_mut(path) {
            rows.push(row);
        } else {
            pending.insert(path.clone(), vec![row]);
        }
    }
    let mut matches = Matches::new();
    for (path, rows) in pending {
        let blocks = verified(&scope.read(&path)?, rows)?;
        if !blocks.is_empty() {
            matches.insert(path, blocks);
        }
    }
    #[cfg(feature = "tracing")]
    tracing::info!(
        files = matches.len(),
        events = number,
        "validated ripgrep input"
    );
    Ok(matches)
}

#[cfg(test)]
mod tests;
