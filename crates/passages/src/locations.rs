//! Source locations are hints over already selected files. Never open a path
//! from the query or use its line number for indexing before checking bounds.

use std::{borrow::Cow, path::Path};

const MAX_REFERENCES: usize = 128;
const MAX_PATH_BYTES: usize = 1024;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Location<'a> {
    path: Cow<'a, str>,
    line: usize,
}

impl<'a> Location<'a> {
    pub(super) fn parse(text: &'a str) -> Vec<Self> {
        let mut rows: Vec<_> = text
            .match_indices([':', '#', '"', '\'', '('])
            .filter_map(|(offset, _)| Self::at(text, offset))
            .take(MAX_REFERENCES)
            .collect();
        // Distinct coverage depends on visiting occurrences in line order.
        rows.sort_unstable_by_key(|row| row.line);
        rows
    }

    fn at(text: &'a str, offset: usize) -> Option<Self> {
        let tail = &text[offset..];
        let digits = tail
            .strip_prefix(':')
            .or_else(|| tail.strip_prefix("#L"))
            .or_else(|| tail.strip_prefix("\", line "))
            .or_else(|| tail.strip_prefix("', line "))
            .or_else(|| tail.strip_prefix('('))?;
        let end = digits
            .bytes()
            .take_while(u8::is_ascii_digit)
            .take(11)
            .count();
        if end == 0 || end > 10 || digits[end..].starts_with(char::is_alphabetic) {
            return None;
        }
        let line = digits[..end].parse::<u32>().ok()? as usize;
        if line == 0 {
            return None;
        }

        let prefix = &text[..offset];
        let start = prefix.ceil_char_boundary(offset.saturating_sub(MAX_PATH_BYTES + 1));
        let suffix = &prefix[start..];
        let path = if tail.starts_with(['"', '\'']) {
            suffix.rsplit_once(tail.as_bytes()[0] as char)?.1
        } else {
            suffix
                .rsplit(|c: char| {
                    !c.is_alphanumeric() && !matches!(c, '.' | '_' | '-' | '/' | '\\')
                })
                .next()?
        };
        if path.len() > MAX_PATH_BYTES || path.contains(['\n', '\r']) {
            return None;
        }
        let name = path.rsplit(['/', '\\']).next()?;
        let (stem, ext) = name.rsplit_once('.')?;
        if stem.is_empty() || !ext.chars().any(char::is_alphabetic) {
            return None;
        }
        let path = if path.contains('\\') {
            Cow::Owned(path.replace('\\', "/"))
        } else {
            Cow::Borrowed(path)
        };
        Some(Self { path, line })
    }

    pub(super) fn within(&self, path: &Path, first: usize, count: usize) -> Option<usize> {
        let local = repo_reaper_search_kernel::line_in_block(self.line, first, count)?;
        if path.as_os_str().is_empty() {
            return None;
        }
        let hint = Path::new(self.path.as_ref());
        (path.ends_with(hint) || hint.ends_with(path)).then_some(local)
    }
}
