//! Search large UTF-8 files with a bounded buffer for sparse hits.

use std::{
    borrow::Cow,
    fs::File,
    io::{self, Read, Seek},
    path::Path,
};

use memchr::{memchr_iter, memmem::Finder};
use regex::Regex;
use repo_reaper_one_indexed::OneIndexed;
use repo_reaper_regex_plan::{line_independent, literal_pattern};
use repo_reaper_text_kernel::{line_prefix, literal_frontier};

use crate::{RegexMatchRef, engine::MAX_RANGES};

const BLOCK: usize = 256 * 1024;

/// A missing result asks the caller to run the general matcher from the start.
/// Like the ordinary scan, a late input error discards *all* hits in the file.
pub(super) fn visit(
    file: &mut File,
    path: &Path,
    regex: &Regex,
    emit: &mut impl FnMut(RegexMatchRef<'_>) -> io::Result<()>,
) -> io::Result<Option<usize>> {
    let needle = literal_pattern(regex.as_str());
    let scanned = if let Some(needle) = needle
        .as_deref()
        .filter(|s| !s.is_empty() && s.len() <= BLOCK)
    {
        scan::<BLOCK>(&mut *file, needle)
    } else if line_independent(regex.as_str()) {
        scan_lines::<BLOCK>(&mut *file, regex)
    } else {
        return Ok(None);
    };
    match scanned {
        Err(_) => Ok(Some(0)),
        Ok(None) => {
            // A long line or accumulated hits exceeded the buffer budget.
            file.rewind()?;
            Ok(None)
        }
        Ok(Some(hits)) => {
            let count = hits.len();
            for hit in hits {
                emit(RegexMatchRef {
                    path,
                    byte_range: hit.start..hit.start + hit.text.len(),
                    line_range: hit.first_line..=hit.last_line,
                    matched_text: &hit.text,
                })?;
            }
            Ok(Some(count))
        }
    }
}

struct Hit<'a> {
    start: usize,
    first_line: OneIndexed,
    last_line: OneIndexed,
    text: Cow<'a, str>,
}

fn breaks(bytes: &[u8]) -> usize {
    memchr_iter(b'\n', bytes).count()
}

fn scan<const N: usize>(mut file: impl Read, needle: &str) -> io::Result<Option<Vec<Hit<'_>>>> {
    debug_assert!(N != 0 && !needle.is_empty());
    let finder = Finder::new(needle);
    let mut hits = Vec::new();
    let needle_breaks = breaks(needle.as_bytes());
    let mut data = Vec::with_capacity(N + needle.len() + 4);
    let (mut base, mut valid, mut preceding_breaks) = (0usize, 0, 0);
    loop {
        let read = file.by_ref().take(N as u64).read_to_end(&mut data)?;
        let eof = read < N;
        // Both scans count at most one LF per byte. Reserve room for the
        // line after the last LF when converting the count to a position.
        if data.len() >= usize::MAX - base {
            return Err(io::ErrorKind::InvalidData.into());
        }
        // The retained overlap may begin inside a scalar. Only validate the
        // new input, including an incomplete suffix from the preceding read.
        valid += match str::from_utf8(&data[valid..]) {
            Ok(rest) => rest.len(),
            Err(e) if !eof && e.error_len().is_none() => e.valid_up_to(),
            Err(_) => return Err(io::ErrorKind::InvalidData.into()),
        };
        let mut through = 0;
        for start in finder.find_iter(&data[..valid]) {
            if hits.len() == MAX_RANGES {
                return Ok(None);
            }
            preceding_breaks += breaks(&data[through..start]);
            let first_line = OneIndexed::from_zero_indexed(preceding_breaks);
            preceding_breaks += needle_breaks;
            hits.push(Hit {
                start: base + start,
                first_line,
                last_line: OneIndexed::from_zero_indexed(preceding_breaks),
                text: Cow::Borrowed(needle),
            });
            through = start + needle.len();
        }
        if eof {
            return Ok(Some(hits));
        }
        let cut = literal_frontier(valid, through, needle.len());
        preceding_breaks += breaks(&data[through..cut]);
        data.copy_within(cut.., 0);
        data.truncate(data.len() - cut);
        base += cut;
        valid -= cut;
    }
}

/// Search complete lines together. A line feed can neither participate in a
/// match nor affect the meaning of a neighboring match for these patterns.
fn scan_lines<const N: usize>(
    mut file: impl Read,
    regex: &Regex,
) -> io::Result<Option<Vec<Hit<'static>>>> {
    let mut hits = Vec::new();
    let mut data = Vec::with_capacity(N + 1);
    let (mut base, mut preceding_breaks, mut saved) = (0usize, 0, 0);
    loop {
        let room = N - data.len();
        let read = file.by_ref().take(room as u64).read_to_end(&mut data)?;
        let eof = read < room;
        if data.len() >= usize::MAX - base {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let end = line_prefix(&data, eof);
        if end == 0 && !eof {
            return Ok(None);
        }
        let text = str::from_utf8(&data[..end]).map_err(|_| io::ErrorKind::InvalidData)?;
        let mut through = 0;
        for found in regex.find_iter(text) {
            if hits.len() == MAX_RANGES || found.len() > BLOCK - saved {
                return Ok(None);
            }
            saved += found.len();
            preceding_breaks += breaks(&data[through..found.start()]);
            let line = OneIndexed::from_zero_indexed(preceding_breaks);
            hits.push(Hit {
                start: base + found.start(),
                first_line: line,
                last_line: line,
                text: Cow::Owned(found.as_str().to_owned()),
            });
            through = found.end();
        }
        if eof {
            return Ok(Some(hits));
        }
        preceding_breaks += breaks(&data[through..end]);
        data.copy_within(end.., 0);
        data.truncate(data.len() - end);
        base += end;
    }
}

/// Exercise carry handling at arbitrary block widths in differential tests.
///
/// Reads `source` in `N`-byte blocks and returns the 0-based byte offset and
/// 1-based line of each non-overlapping occurrence of `needle`, in order.
/// Returns `None` above 2048 hits, where the caller should use a full scan.
/// Fails if `source` is not valid UTF-8, even after a hit.
///
/// Panics if `N` is zero or `needle` is empty.
///
/// ```
/// use repo_reaper_one_indexed::OneIndexed;
/// use repo_reaper_regex_search::literal_offsets;
///
/// let source = "add\nsub\nadd\n";
/// let hits = literal_offsets::<2>(source.as_bytes(), "add")?;
/// assert_eq!(hits, Some(vec![(0, OneIndexed::MIN), (8, OneIndexed::new(3).unwrap())]));
/// assert!(literal_offsets::<2>(b"add\xff", "add").is_err());
/// # Ok::<(), std::io::Error>(())
/// ```
#[cfg(feature = "test-support")]
pub fn literal_offsets<const N: usize>(
    source: &[u8],
    needle: &str,
) -> io::Result<Option<Vec<(usize, OneIndexed)>>> {
    assert!(N > 0 && !needle.is_empty());
    Ok(scan::<N>(source, needle)?.map(|hits| {
        hits.into_iter()
            .map(|hit| (hit.start, hit.first_line))
            .collect()
    }))
}

/// Compare the small-buffer path with a whole-source regex in tests.
///
/// Matches complete lines through an `N`-byte buffer and returns hits in order,
/// each with an empty path. Returns `None` when a line does not fit in the
/// buffer, there are more than 2048 hits, or their text exceeds 256 KiB. Fails
/// if the text it reads is not valid UTF-8.
///
/// Panics if `N` is zero or `regex` could match a line feed, match the empty
/// string or depend on neighboring text, as `^` and `\b` do.
///
/// ```
/// use regex::Regex;
/// use repo_reaper_regex_search::line_matches;
///
/// let regex = Regex::new("ad+").unwrap();
/// let hits = line_matches::<8>(b"add\nsub\nad\n", &regex)?.unwrap();
/// assert_eq!(hits.len(), 2);
/// assert_eq!(hits[1].byte_range, 8..10);
/// assert_eq!(hits[1].line_range.start().get(), 3);
/// assert_eq!(hits[1].line_range.end().get(), 3);
/// assert_eq!(hits[1].matched_text, "ad");
///
/// assert_eq!(line_matches::<8>(b"a line longer than the buffer", &regex)?, None);
/// # Ok::<(), std::io::Error>(())
/// ```
#[cfg(feature = "test-support")]
pub fn line_matches<const N: usize>(
    source: &[u8],
    regex: &Regex,
) -> io::Result<Option<Vec<crate::RegexSearchMatch>>> {
    assert!(N > 0 && line_independent(regex.as_str()));
    Ok(scan_lines::<N>(source, regex)?.map(|hits| {
        hits.into_iter()
            .map(|hit| crate::RegexSearchMatch {
                path: Default::default(),
                byte_range: hit.start..hit.start + hit.text.len(),
                line_range: hit.first_line..=hit.last_line,
                matched_text: hit.text.into_owned(),
            })
            .collect()
    }))
}

#[cfg(test)]
mod tests {
    use quickcheck::quickcheck;

    use super::*;

    fn compare<const N: usize>(text: &str, needle: &str) -> bool {
        let hits = scan::<N>(text.as_bytes(), needle).unwrap().unwrap();
        let line = |at| 1 + text[..at].bytes().filter(|&b| b == b'\n').count();
        let expected = text
            .match_indices(needle)
            .map(|(start, matched)| (start, line(start), line(start + matched.len()), matched));
        hits.iter()
            .map(|hit| {
                (
                    hit.start,
                    hit.first_line.get(),
                    hit.last_line.get(),
                    hit.text.as_ref(),
                )
            })
            .eq(expected)
    }

    #[test]
    fn adjacent_multiline_literals_share_the_line_at_the_split() {
        let hits = scan::<2>(&b"\nx\ny\nx\ny\n"[..], "x\ny\n")
            .unwrap()
            .unwrap();
        let rows: Vec<_> = hits
            .iter()
            .map(|hit| (hit.start, hit.first_line.get(), hit.last_line.get()))
            .collect();
        assert_eq!(rows, [(1, 2, 4), (5, 4, 6)]);
    }

    #[test]
    fn no_half_scalar_or_overlapping_match_is_reported_twice() {
        for text in ["aaaaaaa", "🔬λ🔬λ🔬", "α\nα\nα\nα", "\0\r\n\0", ""] {
            for needle in ["aa", "aaa", "🔬λ🔬", "α\nα", "\0", "\r\n"] {
                assert!(compare::<1>(text, needle));
                assert!(compare::<3>(text, needle));
            }
        }
    }

    #[test]
    fn incomplete_or_invalid_suffix_discards_earlier_hits() {
        for tail in [&b"\xff"[..], b"\xf0", b"\xf0\x9f", b"\xe0\x80\x80"] {
            let data = [b"abc\nabc\n", tail].concat();
            assert!(scan::<1>(&*data, "abc").is_err());
            assert!(scan::<8>(&*data, "abc").is_err());
        }
    }

    #[test]
    fn dense_fallback_rewinds_before_emitting_anything() {
        let mut file = tempfile::tempfile().unwrap();
        io::Write::write_all(&mut file, &[b'x'; MAX_RANGES + 1]).unwrap();
        file.rewind().unwrap();
        let regex = Regex::new("x").unwrap();
        let count = visit(&mut file, Path::new("dense"), &regex, &mut |_| panic!()).unwrap();
        assert_eq!(count, None);
        assert_eq!(file.stream_position().unwrap(), 0);
    }

    #[test]
    fn variable_length_matches_respect_partial_and_unterminated_lines() {
        let regex = Regex::new(r"(?i)(add|β+)[^\n]*").unwrap();
        assert!(line_independent(regex.as_str()));
        let text = "add\r\n\nü\nββ\n\nADD🔬";
        let hits = scan_lines::<8>(text.as_bytes(), &regex).unwrap().unwrap();
        assert!(hits.iter().all(|hit| hit.first_line == hit.last_line));
        let rows: Vec<_> = hits
            .iter()
            .map(|h| (h.start, h.first_line.get(), h.text.as_ref()))
            .collect();
        assert_eq!(rows, [(0, 1, "add\r"), (9, 4, "ββ"), (15, 6, "ADD🔬")]);
        assert!(scan_lines::<4>(b"abc\nadd\n\xff".as_slice(), &regex).is_err());
        assert!(
            scan_lines::<8>(b"add\n12345678".as_slice(), &regex)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn fallback_after_a_hit_never_leaks_partial_results() {
        let mut file = tempfile::tempfile().unwrap();
        io::Write::write_all(&mut file, b"match\n").unwrap();
        file.set_len((BLOCK + 6) as u64).unwrap();
        file.rewind().unwrap();
        let regex = Regex::new("mat.+").unwrap();
        let count = visit(&mut file, Path::new("long"), &regex, &mut |_| panic!()).unwrap();
        assert_eq!(count, None);
        assert_eq!(file.stream_position().unwrap(), 0);
    }

    quickcheck! {
        fn arbitrary_splits_agree_with_contiguous_search(
            prefix: String, needle: String, suffix: String
        ) -> bool {
            if needle.is_empty() {
                return true;
            }
            let text = format!("{prefix}{needle}{needle}\n{suffix}{needle}");
            compare::<3>(&text, &needle) && compare::<17>(&text, &needle)
        }
    }
}
