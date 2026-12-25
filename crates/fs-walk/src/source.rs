use std::{
    fs::File,
    io::{self, Read},
    path::Path,
};

/// Reads a whole file as text, accepting only UTF-8 without NUL bytes.
///
/// Ranked search uses this to exclude binary files. The text is returned
/// unchanged, including any byte order mark. Large binaries are cheap to reject
/// when the first 8 KiB already contain a NUL or invalid UTF-8.
///
/// # Errors
///
/// [`InvalidData`](io::ErrorKind::InvalidData) means the file is binary or not
/// UTF-8. Any other kind comes from opening or reading the file.
///
/// ```
/// use std::io::ErrorKind;
///
/// use repo_reaper_fs_walk::read_source;
///
/// let dir = tempfile::tempdir()?;
/// let text = dir.path().join("notes.md");
/// std::fs::write(&text, "naïve café")?;
/// assert_eq!(read_source(&text)?, "naïve café");
///
/// let binary = dir.path().join("a.out");
/// std::fs::write(&binary, b"ELF\0")?;
/// assert_eq!(read_source(&binary).unwrap_err().kind(), ErrorKind::InvalidData);
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn read_source(path: &Path) -> io::Result<String> {
    read_text(File::open(path)?, |file| {
        file.metadata().map_or(0, |m| m.len())
    })
}

/// Reads the same handle the caller validated, without reopening its path.
///
/// Accepts the same text as [`read_source`]. Reading starts at the handle's
/// current position, so rewind it first if it has already been read from.
///
/// # Errors
///
/// Returns [`InvalidInput`](io::ErrorKind::InvalidInput) if the handle is not a
/// regular file, such as a directory or pipe. Otherwise as for [`read_source`].
///
/// ```
/// use std::fs::{self, File};
///
/// use repo_reaper_fs_walk::read_regular_source;
///
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("lib.rs");
/// fs::write(&path, "original")?;
/// let file = File::open(&path)?;
///
/// // Another process swaps the path after it was opened.
/// fs::rename(&path, dir.path().join("old.rs"))?;
/// fs::write(&path, "replacement")?;
///
/// assert_eq!(read_regular_source(file)?, "original");
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn read_regular_source(file: File) -> io::Result<String> {
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected a regular file",
        ));
    }
    read_text(file, |_| metadata.len())
}

const PROBE: usize = 8192;
const WINDOW: usize = 1 << 20;

fn read_text<R: Read>(mut file: R, size: impl Fn(&R) -> u64) -> io::Result<String> {
    let mut bytes = Vec::with_capacity(PROBE);
    let mut limit = PROBE;
    loop {
        let start = bytes.len();
        let n = file.by_ref().take(limit as u64).read_to_end(&mut bytes)?;
        if memchr::memchr(0, &bytes[start..]).is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "binary file contains a NUL byte",
            ));
        }
        if n < limit {
            if start == 0 {
                // A caller retaining many short files needn't retain a
                // probe-sized allocation for each one.
                bytes.shrink_to_fit();
            }
            break;
        }
        if start == 0 {
            // A scalar can straddle the probe. Only a definite error makes every
            // possible continuation invalid. Validate the complete string at EOF.
            if let Err(err) = str::from_utf8(&bytes)
                && err.error_len().is_some()
            {
                return Err(io::Error::new(io::ErrorKind::InvalidData, err));
            }
            // Only a full, viable probe justifies a size lookup. A spare
            // byte lets read_to_end check EOF without growing the buffer.
            let capacity = size(&file).clamp(PROBE as u64, WINDOW as u64) as usize;
            bytes.reserve_exact(capacity + 1 - PROBE);
            limit = WINDOW;
        }
    }
    String::from_utf8(bytes)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err.utf8_error()))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Chunks<'a> {
        data: &'a [u8],
        size: usize,
        interrupt: bool,
    }

    impl Read for Chunks<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.interrupt = !self.interrupt;
            if self.interrupt {
                return Err(io::ErrorKind::Interrupted.into());
            }
            let n = self.size.min(buf.len());
            self.data.read(&mut buf[..n])
        }
    }

    fn check(data: &[u8], size: usize) -> bool {
        let actual = read_text(
            Chunks {
                data,
                size,
                interrupt: false,
            },
            |_| 0,
        );
        let expected = str::from_utf8(data).ok().filter(|_| !data.contains(&0));
        match actual {
            Ok(text) => Some(text.as_str()) == expected,
            Err(e) => e.kind() == io::ErrorKind::InvalidData && expected.is_none(),
        }
    }

    #[test]
    fn split_scalars_and_truncated_tails() {
        for width in 1..=9 {
            for offset in 0..=4 {
                let text = format!("{}😀ß字🐙", "x".repeat(PROBE - offset));
                for end in text.len() - 4..=text.len() {
                    let data = &text.as_bytes()[..end];
                    assert!(check(data, width));
                    assert!(check(data, PROBE));
                }
            }
        }
    }

    #[test]
    fn only_a_full_viable_probe_requests_a_size_hint() {
        for len in [0, 1, PROBE - 1] {
            let bytes = vec![b'x'; len];
            let text = read_text(&bytes[..], |_| panic!("short source")).unwrap();
            assert_eq!(text.as_bytes(), bytes);
        }
        for bad in [0, 0xff] {
            let data = [bad; PROBE];
            let error = read_text(&data[..], |_| panic!("invalid source")).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        }
        for len in [PROBE, PROBE + 1, 2 * PROBE] {
            let data = vec![b'x'; len];
            for hint in [0, u64::MAX] {
                let text = read_text(&data[..], |_| hint).unwrap();
                assert_eq!(text.as_bytes(), data);
            }
        }
    }

    #[test]
    fn the_estimate_does_not_limit_or_pad_reads() {
        let mut data = vec![b'a'; PROBE + WINDOW + 1];
        for len in [0, PROBE - 1, PROBE, PROBE + 1, PROBE + WINDOW, data.len()] {
            for estimate in [0, PROBE, WINDOW] {
                let text = read_text(&data[..len], |_| estimate as u64).unwrap();
                assert_eq!(text.as_bytes(), &data[..len]);
            }
        }
        data[PROBE + WINDOW] = 0;
        assert_eq!(
            read_text(&data[..], |_| PROBE as u64).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn stop_on_the_first_invalid_chunk() {
        for bad in [0, 0xff] {
            let mut prefix = [b'x'; PROBE];
            prefix[PROBE - 1] = bad;
            let mut input = prefix.as_slice().chain(b"unread".as_slice());
            assert_eq!(
                read_text(&mut input, |_| PROBE as u64).unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
            assert_eq!(*input.get_ref().1, b"unread");
        }
    }

    #[test]
    fn a_read_failure_cannot_return_a_partial_file() {
        struct Fail;
        impl Read for Fail {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                Err(io::ErrorKind::PermissionDenied.into())
            }
        }
        for len in [3, PROBE, PROBE + 5] {
            let prefix = vec![b'x'; len];
            let input = prefix.as_slice().chain(Fail);
            assert_eq!(
                read_text(input, |_| PROBE as u64).unwrap_err().kind(),
                io::ErrorKind::PermissionDenied
            );
        }
    }

    quickcheck::quickcheck! {
        fn arbitrary_bytes_match_whole_file(data: Vec<u8>, size: u8) -> bool {
            check(&data, usize::from(size) + 1)
        }
        fn valid_text_matches_whole_file(text: String, size: u8) -> bool {
            check(text.as_bytes(), usize::from(size) % 8 + 1)
        }
        fn arbitrary_bytes_across_the_probe(data: Vec<u8>, offset: u8) -> bool {
            let mut input = vec![b'x'; PROBE - usize::from(offset % 8)];
            input.extend_from_slice(&data);
            check(&input, 1021)
        }
    }
}
