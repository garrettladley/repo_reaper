//! Verify supplied ranges in line order. Keep only the current read window and
//! the requested bytes, independent of the number of lines in the source.
use std::{io::Read, path::Path};

use anyhow::{Context, Result, ensure};
use memchr::{memchr, memchr_iter, memrchr};
use repo_reaper_one_indexed::OneIndexed;
use repo_reaper_text_kernel::covered_bytes;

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
    let mut line = OneIndexed::MIN;
    for i in order {
        let row = &rows[i];
        let previous = if i == 0 { 0 } else { rows[i - 1].end };
        let value = &text[previous..row.end];
        source.advance(row.first.get() - line.get(), row.offset)?;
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
                // The supplied offset lies beyond this window, so the
                // requested line start must lie beyond it too.
                let count = memchr_iter(b'\n', data).count();
                ensure!(count < lines, "{BAD_LINE}");
                lines -= count;
                self.consume(data.len())?;
            } else {
                let (n, remaining) = implicit_advance(data, lines);
                self.consume(n)?;
                lines = remaining;
            }
        }
        ensure!(at.is_none_or(|n| n == self.position), "{BAD_LINE}");
        Ok(())
    }

    /// Do not consume here. The next supplied row can overlap this one.
    fn check(&mut self, value: &str) -> Result<()> {
        // The source cursor may never advance to this row's end.
        self.position.checked_add(value.len()).context(BAD_LINE)?;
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

#[test]
fn a_verified_row_must_have_a_representable_end_offset() {
    let mut window = Window::<_, 2>::new(&b"x\n"[..], 2);
    window.position = usize::MAX - 2;
    assert!(window.check("x\n").is_ok());
    window.position = usize::MAX - 1;
    assert!(window.check("x\n").is_err());
}

/// Return the bytes through the requested LF, or the whole window and
/// the number of LFs still missing. A large overlapping event can leave
/// megabytes buffered. Grow the search with the gap between row starts.
fn implicit_advance(data: &[u8], mut lines: usize) -> (usize, usize) {
    debug_assert!(lines > 0);
    let mut lo = 0;
    // Each LF costs at least one byte. After the first probe each new
    // slice is at most twice as long as the prefix already skipped.
    let mut step = lines.saturating_mul(4).max(128);
    while lines > 8 && lo < data.len() {
        let mut hi = lo.saturating_add(step).min(data.len());
        let mut count = memchr_iter(b'\n', &data[lo..hi]).count();
        if count < lines {
            lines -= count;
            lo = hi;
            step = step.saturating_mul(2);
            continue;
        }
        // The target is in [lo, hi). Count only the left half on each
        // split and keep the ordinal relative to the surviving slice.
        while hi - lo > 64 && count != lines && lines > 4 {
            let mid = lo + (hi - lo) / 2;
            let left = memchr_iter(b'\n', &data[lo..mid]).count();
            if left < lines {
                lo = mid;
                lines -= left;
                count -= left;
            } else {
                hi = mid;
                count = left;
            }
        }
        let index = if count == lines {
            memrchr(b'\n', &data[lo..hi])
        } else {
            memchr_iter(b'\n', &data[lo..hi]).nth(lines - 1)
        };
        return (lo + index.expect("newline counted in slice") + 1, 0);
    }
    for n in memchr_iter(b'\n', &data[lo..]) {
        lines -= 1;
        if lines == 0 {
            return (lo + n + 1, 0);
        }
    }
    (data.len(), lines)
}

/// Overlapping verified pieces agree byte for byte. Append just the
/// uncovered suffix. Retire a connected group only if it contains a match.
#[derive(Default)]
pub(super) struct Regions {
    active: Option<(Block, bool)>,
    complete: Vec<Block>,
}

impl Regions {
    pub(super) fn push(&mut self, first: OneIndexed, start: usize, text: &str, matched: bool) {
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
