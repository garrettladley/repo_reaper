use std::{
    fs::File,
    io::{self, Read},
    path::Path,
};

/// Ranked search accepts UTF-8 text and excludes NUL-containing binary files.
pub fn read_source(path: &Path) -> io::Result<String> {
    let file = File::open(path)?;
    let estimate = file
        .metadata()
        .map_or(PROBE, |m| m.len().min(WINDOW as u64) as usize);
    read_text(file, estimate)
}

/// Read the same handle the caller validated, without reopening its path.
pub fn read_regular_source(file: File) -> io::Result<String> {
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected a regular file",
        ));
    }
    read_text(file, metadata.len().min(WINDOW as u64) as usize)
}

const PROBE: usize = 8192;
const WINDOW: usize = 1 << 20;

fn read_text(mut file: impl Read, estimate: usize) -> io::Result<String> {
    // A spare byte lets read_to_end probe for EOF without growing the buffer.
    let mut bytes = Vec::with_capacity(estimate + 1);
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
            break;
        }
        // A scalar can straddle the probe. Only a definite error makes every
        // possible continuation invalid. Validate the complete string at EOF.
        if start == 0
            && let Err(err) = str::from_utf8(&bytes)
            && err.error_len().is_some()
        {
            return Err(io::Error::new(io::ErrorKind::InvalidData, err));
        }
        limit = WINDOW;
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
            0,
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
    fn the_estimate_does_not_limit_or_pad_reads() {
        let mut data = vec![b'a'; PROBE + WINDOW + 1];
        for len in [0, PROBE - 1, PROBE, PROBE + 1, PROBE + WINDOW, data.len()] {
            for estimate in [0, PROBE, WINDOW] {
                let text = read_text(&data[..len], estimate).unwrap();
                assert_eq!(text.as_bytes(), &data[..len]);
            }
        }
        data[PROBE + WINDOW] = 0;
        assert_eq!(
            read_text(&data[..], PROBE).unwrap_err().kind(),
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
                read_text(&mut input, PROBE).unwrap_err().kind(),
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
        let input = b"abc".as_slice().chain(Fail);
        assert_eq!(
            read_text(input, PROBE).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
    }

    quickcheck::quickcheck! {
        fn arbitrary_bytes_match_whole_file(data: Vec<u8>, size: u8) -> bool {
            check(&data, usize::from(size) + 1)
        }
        fn valid_text_matches_whole_file(text: String, size: u8) -> bool {
            check(text.as_bytes(), usize::from(size) % 8 + 1)
        }
    }
}
