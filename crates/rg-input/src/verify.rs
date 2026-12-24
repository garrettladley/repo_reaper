//! Verify supplied ranges in line order. Keep only the current read window and
//! the requested bytes, independent of the number of lines in the source.
use std::{io::Read, path::Path};

use anyhow::{Context, Result, ensure};
use memchr::{memchr, memchr_iter};
use repo_reaper_search_kernel::covered_bytes;

use super::{Block, Pending, Scope};

const CHUNK: usize = 64 * 1024;
const BAD_LINE: &str = "ripgrep coordinates or text do not match current source";

pub(super) fn read_verified(scope: &Scope, path: &Path, pending: &Pending) -> Result<Vec<Block>> {
    let file = scope.open(path)?;
    let metadata = file.metadata()?;
    ensure!(metadata.is_file(), "expected a regular file");
    verified::<CHUNK>(file, metadata.len(), pending)
}

pub(super) fn verified<const N: usize>(
    file: impl Read,
    estimate: u64,
    Pending { text, rows }: &Pending,
) -> Result<Vec<Block>> {
    let mut source = Window::<_, N>::new(file, estimate);
    let mut order = (0..rows.len()).collect::<Vec<_>>();
    order.sort_unstable_by_key(|&i| rows[i].first);
    let mut regions = Regions::default();
    let mut line = 1;
    for i in order {
        let row = &rows[i];
        let previous = if i == 0 { 0 } else { rows[i - 1].end };
        let value = &text[previous..row.end];
        source.advance(row.first.checked_sub(line).context(BAD_LINE)?, row.offset)?;
        source.check(value)?;
        regions.push(row.first, source.position, value, row.matched);
        line = row.first;
    }
    source.finish()?;
    Ok(regions.finish())
}

/// The unread range is `start..valid`. At most three bytes beyond it can
/// belong to an incomplete UTF-8 scalar. Keep them for the next read.
struct Window<R, const N: usize> {
    file: R,
    bytes: Vec<u8>,
    start: usize,
    valid: usize,
    position: usize,
    eof: bool,
}

impl<R: Read, const N: usize> Window<R, N> {
    fn new(file: R, estimate: u64) -> Self {
        Self {
            file,
            bytes: Vec::with_capacity(estimate.min(N as u64) as usize + 1),
            start: 0,
            valid: 0,
            position: 0,
            eof: false,
        }
    }

    fn refill(&mut self) -> Result<()> {
        if self.start != 0 {
            self.bytes.copy_within(self.start.., 0);
            self.bytes.truncate(self.bytes.len() - self.start);
            self.valid -= self.start;
            self.start = 0;
        }
        let n = self
            .file
            .by_ref()
            .take(N as u64)
            .read_to_end(&mut self.bytes)?;
        self.eof = n < N;
        let new = &self.bytes[self.valid..];
        ensure!(memchr(0, new).is_none(), "binary file contains a NUL byte");
        self.valid += match str::from_utf8(new) {
            Ok(_) => new.len(),
            Err(e) if !self.eof && e.error_len().is_none() => e.valid_up_to(),
            Err(e) => return Err(e.into()),
        };
        Ok(())
    }

    fn consume(&mut self, n: usize) -> Result<()> {
        self.start += n;
        self.position = self.position.checked_add(n).context(BAD_LINE)?;
        Ok(())
    }

    /// Skip whole chunks by counting line feeds. The final offset must be
    /// exactly the byte following the requested line feed.
    fn advance(&mut self, mut lines: usize, at: Option<usize>) -> Result<()> {
        while lines > 0 {
            if self.start == self.valid {
                ensure!(!self.eof, "{BAD_LINE}");
                self.refill()?;
            }
            let data = &self.bytes[self.start..self.valid];
            if let Some(offset) = at {
                let n = offset.checked_sub(self.position).context(BAD_LINE)?;
                if let Some(prefix) = data.get(..n) {
                    ensure!(
                        prefix.last() == Some(&b'\n')
                            && memchr_iter(b'\n', prefix).count() == lines,
                        "{BAD_LINE}"
                    );
                    return self.consume(n);
                }
            }
            // For adjacent implicit rows, stop as soon as the target line
            // begins instead of recounting the whole unread window.
            if at.is_none() && lines <= 32 {
                for n in memchr_iter(b'\n', data) {
                    lines -= 1;
                    if lines == 0 {
                        return self.consume(n + 1);
                    }
                }
                self.consume(data.len())?;
                continue;
            }
            let count = memchr_iter(b'\n', data).count();
            if count >= lines {
                ensure!(at.is_none(), "{BAD_LINE}");
                let n = memchr_iter(b'\n', data).nth(lines - 1).context(BAD_LINE)?;
                return self.consume(n + 1);
            }
            lines -= count;
            self.consume(data.len())?;
        }
        ensure!(at.is_none_or(|n| n == self.position), "{BAD_LINE}");
        Ok(())
    }

    /// Do not consume here. The next supplied row can overlap this one.
    fn check(&mut self, value: &str) -> Result<()> {
        let terminated = value.ends_with('\n');
        let needed = value.len() + usize::from(!terminated);
        while !self.eof && self.valid - self.start < needed {
            self.refill()?;
        }
        let data = &self.bytes[self.start..self.valid];
        ensure!(
            (terminated || data.len() == value.len()) && data.starts_with(value.as_bytes()),
            "{BAD_LINE}"
        );
        Ok(())
    }

    /// Unmatched suffixes must still be valid text.
    fn finish(mut self) -> Result<()> {
        while !self.eof {
            self.start = self.valid;
            self.refill()?;
        }
        Ok(())
    }
}

/// Overlapping verified pieces agree byte for byte. Append just the
/// uncovered suffix. Retire a connected group only if it contains a match.
#[derive(Default)]
pub(super) struct Regions {
    active: Option<(Block, bool)>,
    complete: Vec<Block>,
}

impl Regions {
    pub(super) fn push(&mut self, first: usize, start: usize, text: &str, matched: bool) {
        if let Some((block, hit)) = &mut self.active
            && let Some(shared) =
                covered_bytes(block.start_byte, block.content.len(), start, text.len())
        {
            block.content.push_str(&text[shared..]);
            *hit |= matched;
            return;
        }
        self.retire();
        self.active = Some((
            Block {
                first_line: first,
                start_byte: start,
                content: text.to_owned(),
            },
            matched,
        ));
    }

    fn retire(&mut self) {
        if let Some((block, true)) = self.active.take() {
            self.complete.push(block);
        }
    }

    pub(super) fn finish(mut self) -> Vec<Block> {
        self.retire();
        self.complete
    }
}
