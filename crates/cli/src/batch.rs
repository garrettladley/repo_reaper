//! Framing shared by ranked and regular expression requests.
use std::io::{self, BufRead, Read};

use anyhow::Result;

pub(crate) fn requests(mut handle: impl FnMut(&str) -> Result<()>) -> Result<()> {
    const MAX_RECORD_BYTES: u64 = 1 << 20;
    let mut input = io::stdin().lock();
    let mut record = Vec::new();
    for line in 1u64.. {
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
