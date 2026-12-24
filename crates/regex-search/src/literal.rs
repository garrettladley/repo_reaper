//! Search large UTF-8 files with a bounded buffer for sparse literal hits.

use std::{
    fs::File,
    io::{self, Read, Seek},
    path::Path,
};

use memchr::{memchr_iter, memmem::Finder};
use regex::Regex;
use repo_reaper_regex_plan::literal_pattern;
use repo_reaper_search_kernel::literal_frontier;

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
    let Some(needle) =
        literal_pattern(regex.as_str()).filter(|s| !s.is_empty() && s.len() <= BLOCK)
    else {
        return Ok(None);
    };
    match scan::<BLOCK>(&mut *file, &needle) {
        Err(_) => Ok(Some(0)),
        Ok(None) => {
            // Too many hits to retain until validation reaches EOF.
            file.rewind()?;
            Ok(None)
        }
        Ok(Some(hits)) => {
            let count = hits.offsets.len();
            for (start, line) in hits.offsets {
                emit(RegexMatchRef {
                    path,
                    byte_range: start..start + needle.len(),
                    line_range: line..=line + hits.breaks,
                    matched_text: &needle,
                })?;
            }
            Ok(Some(count))
        }
    }
}

struct Hits {
    offsets: Vec<(usize, usize)>,
    breaks: usize,
}

fn breaks(bytes: &[u8]) -> usize {
    memchr_iter(b'\n', bytes).count()
}

fn scan<const N: usize>(mut file: impl Read, needle: &str) -> io::Result<Option<Hits>> {
    debug_assert!(N != 0 && !needle.is_empty());
    let finder = Finder::new(needle);
    let mut hits = Hits {
        offsets: Vec::new(),
        breaks: breaks(needle.as_bytes()),
    };
    let mut data = Vec::with_capacity(N + needle.len() + 4);
    let (mut base, mut valid, mut line) = (0usize, 0, 1);
    loop {
        let read = file.by_ref().take(N as u64).read_to_end(&mut data)?;
        let eof = read < N;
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
            if hits.offsets.len() == MAX_RANGES {
                return Ok(None);
            }
            line += breaks(&data[through..start]);
            hits.offsets.push((base + start, line));
            line += hits.breaks;
            through = start + needle.len();
        }
        if eof {
            return Ok(Some(hits));
        }
        let cut = literal_frontier(valid, through, needle.len());
        line += breaks(&data[through..cut]);
        data.copy_within(cut.., 0);
        data.truncate(data.len() - cut);
        base += cut;
        valid -= cut;
    }
}

/// Exercise carry handling at arbitrary block widths in differential tests.
#[cfg(feature = "test-support")]
pub fn literal_offsets<const N: usize>(
    source: &[u8],
    needle: &str,
) -> io::Result<Option<Vec<(usize, usize)>>> {
    assert!(N > 0 && !needle.is_empty());
    Ok(scan::<N>(source, needle)?.map(|hits| hits.offsets))
}

#[cfg(test)]
mod tests {
    use quickcheck::quickcheck;

    use super::*;

    fn compare<const N: usize>(text: &str, needle: &str) -> bool {
        let hits = scan::<N>(text.as_bytes(), needle).unwrap().unwrap();
        let expected = text.match_indices(needle).map(|(start, _)| {
            (
                start,
                1 + text[..start].bytes().filter(|&b| b == b'\n').count(),
            )
        });
        hits.offsets.into_iter().eq(expected)
            && hits.breaks == needle.bytes().filter(|&b| b == b'\n').count()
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
