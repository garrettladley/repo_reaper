//! Map line numbers to byte ranges without a pointer per line.

use memchr::memchr_iter;
use repo_reaper_one_indexed::OneIndexed;
use repo_reaper_text_kernel::newline_block;

const BLOCK: usize = 2048;

/// A checkpoint counts the newlines through one complete block. Short
/// files need no checkpoints. Blocks can split arbitrary UTF-8 characters.
pub(super) struct Lines<'a> {
    bytes: &'a [u8],
    checkpoints: Vec<usize>,
    pub(super) count: usize,
}

impl<'a> Lines<'a> {
    pub(super) fn new(source: &'a str) -> Self {
        let bytes = source.as_bytes();
        let (blocks, tail) = bytes.as_chunks::<BLOCK>();
        let mut checkpoints = Vec::with_capacity(blocks.len());
        let mut count = 0;
        for block in blocks {
            count += memchr_iter(b'\n', block).count();
            checkpoints.push(count);
        }
        count += memchr_iter(b'\n', tail).count();
        count += usize::from(!bytes.is_empty() && !bytes.ends_with(b"\n"));
        Self {
            bytes,
            checkpoints,
            count,
        }
    }

    #[inline]
    fn prior(&self, block: usize) -> usize {
        if block == 0 {
            0
        } else {
            self.checkpoints[block - 1]
        }
    }

    /// Byte offset of a zero-based row, with a sentinel for the end.
    pub(super) fn offset(&self, row: usize) -> usize {
        if row == 0 {
            return 0;
        }
        if row == self.count {
            return self.bytes.len();
        }
        let (block, ordinal) = newline_block(&self.checkpoints, row - 1);
        let base = block * BLOCK;
        let newline = memchr_iter(b'\n', &self.bytes[base..])
            .nth(ordinal)
            .expect("interior rows follow a newline");
        base + newline + 1
    }

    /// Line containing a byte, including its newline.
    pub(super) fn number(&self, byte: usize) -> OneIndexed {
        let block = byte / BLOCK;
        let local = memchr_iter(b'\n', &self.bytes[block * BLOCK..byte]).count();
        OneIndexed::from_zero_indexed(self.prior(block) + local)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(source: &str) -> bool {
        let lines = Lines::new(source);
        let mut counter = 0;
        let mut cursor = 0;
        for row in source.split_inclusive('\n') {
            if lines.offset(counter) != cursor || lines.number(cursor).to_zero_indexed() != counter
            {
                return false;
            }
            counter += 1;
            cursor += row.len();
            if lines.number(cursor - 1).get() != counter {
                return false;
            }
        }
        lines.count == counter && lines.offset(counter) == source.len()
    }

    #[test]
    fn checkpoints_inside_newlines_words_and_code_points() {
        for n in [0, BLOCK - 1, BLOCK, BLOCK + 1, BLOCK * 2] {
            let gap = "α".repeat(3 * BLOCK);
            let rows = "\n".repeat(n);
            assert!(check(&rows));
            assert!(check(&format!("{rows}{gap}\n{rows}end\r\n")));
            assert!(check(&format!("{rows}{gap}\r\n{gap}")));
        }
    }

    quickcheck::quickcheck! {
        fn offsets_match_splitting(input: String, gap: u16) -> bool {
            let text = input.replace(' ', "\n");
            let padding = "x".repeat(usize::from(gap) % (BLOCK * 3));
            check(&format!("{text}\n{padding}{text}"))
        }
    }
}
