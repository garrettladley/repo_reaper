//! Framing shared by ranked and regular expression requests.
use std::io::{self, BufRead, Read};

use anyhow::Result;

/// Look no further than the input buffer that the first read would fill.
/// Never wait for a writer to close, or swallow an error on a later line.
pub(crate) fn ready(input: &mut io::StdinLock<'_>) -> io::Result<Vec<String>> {
    let count = input.fill_buf()?.len();
    if count == 0 || count > 8192 || !exhausted(input, count) {
        return Ok(Vec::new());
    }
    match decode_group(input.fill_buf()?) {
        Some(lines) => {
            input.consume(count);
            Ok(lines)
        }
        None => Ok(Vec::new()),
    }
}

fn decode_group(buf: &[u8]) -> Option<Vec<String>> {
    // A partial final line must stay in the stream even if a file grows
    // or a FIFO gets a new writer just after we observe EOF.
    if buf.last() != Some(&b'\n') {
        return None;
    }
    let mut lines = Vec::new();
    for line in buf.split_inclusive(|b| *b == b'\n') {
        if lines.len() == 128 {
            return None;
        }
        lines.push(serde_json::from_slice(line).ok()?);
    }
    Some(lines)
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn exhausted(input: &io::StdinLock<'_>, buffered: usize) -> bool {
    use rustix::{
        event::{PollFd, PollFlags, Timespec, poll},
        fs::{FileType, fstat},
        io::ioctl_fionread,
    };
    let Ok(stat) = fstat(input) else { return false };
    match FileType::from_raw_mode(stat.st_mode) {
        FileType::RegularFile => usize::try_from(stat.st_size) == Ok(buffered),
        FileType::Fifo => {
            // HUP alone can still leave unread data in the kernel pipe.
            let mut fds = [PollFd::new(input, PollFlags::IN)];
            poll(&mut fds, Some(&Timespec::default())).is_ok()
                && fds[0].revents().contains(PollFlags::HUP)
                && ioctl_fionread(input) == Ok(0)
        }
        _ => false,
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn exhausted(_: &io::StdinLock<'_>, _: usize) -> bool {
    false
}

pub(crate) fn requests(
    mut input: impl BufRead,
    consumed: usize,
    mut handle: impl FnMut(&str) -> Result<()>,
) -> Result<()> {
    const MAX_RECORD_BYTES: u64 = 1 << 20;
    let mut record = Vec::new();
    for line in consumed as u64 + 1.. {
        record.clear();
        let bytes = input
            .by_ref()
            .take(MAX_RECORD_BYTES + 1)
            .read_until(b'\n', &mut record)?;
        if bytes == 0 {
            break;
        }
        anyhow::ensure!(
            bytes as u64 <= MAX_RECORD_BYTES,
            "batch line {line} exceeds 1 MiB"
        );
        let text: String = serde_json::from_slice(&record)
            .map_err(|_| anyhow::anyhow!("expected a JSON string on batch line {line}"))?;
        handle(&text)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{decode_group, requests};

    #[test]
    fn complete_groups_match_individual_records() {
        let bytes = b"\"one\"\r\n\"two\\nthree\"\n\"\"\n";
        let mut individual = Vec::new();
        requests(&bytes[..], 0, |s| {
            individual.push(s.to_string());
            Ok(())
        })
        .unwrap();
        assert_eq!(decode_group(bytes).unwrap(), individual);
        for incomplete in [
            &bytes[..bytes.len() - 1],
            b"\"a\"\nfalse\n",
            b"\n",
            b"\xff\n",
        ] {
            assert!(decode_group(incomplete).is_none());
        }
        assert_eq!(decode_group(&b"\"\"\n".repeat(128)).unwrap().len(), 128);
        assert!(decode_group(&b"\"\"\n".repeat(129)).is_none());
    }

    #[test]
    fn a_later_error_uses_the_original_stream_line_number() {
        let mut answers = Vec::new();
        let error = requests(&b"\"next\"\n{}\n"[..], 3, |q| {
            answers.push(q.to_string());
            Ok(())
        })
        .unwrap_err();
        assert_eq!(answers, ["next"]);
        assert!(error.to_string().contains("line 5"));
    }
}
