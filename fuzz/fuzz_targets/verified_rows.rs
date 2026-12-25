#![no_main]

use libfuzzer_sys::fuzz_target;
use repo_reaper_one_indexed::OneIndexed;
use repo_reaper_rg_input::{Block, verify_rows};

type Request<'a> = (usize, Option<usize>, &'a str, bool);

// A simple independent oracle. Tag whole source lines, then emit each run
// of tagged lines containing at least one match.
fn materialize(source: &[u8], rows: &[Request<'_>]) -> Option<Vec<Block>> {
    let source = str::from_utf8(source).ok()?;
    if source.as_bytes().contains(&0) {
        return None;
    }
    let mut boundaries = vec![0];
    for line in source.split_inclusive('\n') {
        boundaries.push(boundaries.last()? + line.len());
    }
    let mut tags = vec![0u8; boundaries.len() - 1];
    for &(first, offset, value, matched) in rows {
        let lo = first.checked_sub(1)?;
        let hi = lo.checked_add(value.split_inclusive('\n').count())?;
        let start = *boundaries.get(lo)?;
        let end = *boundaries.get(hi)?;
        if value.is_empty() || offset.is_some_and(|at| at != start) || &source[start..end] != value
        {
            return None;
        }
        for tag in &mut tags[lo..hi] {
            *tag |= 1 + u8::from(matched);
        }
    }

    let mut blocks = Vec::new();
    let mut pos = 0;
    while pos < tags.len() {
        if tags[pos] == 0 {
            pos += 1;
            continue;
        }
        let lo = pos;
        while pos < tags.len() && tags[pos] != 0 {
            pos += 1;
        }
        if tags[lo..pos].iter().any(|&tag| tag >= 2) {
            blocks.push(Block {
                first_line: OneIndexed::from_zero_indexed(lo),
                start_byte: boundaries[lo],
                content: source[boundaries[lo]..boundaries[pos]].to_owned(),
            });
        }
    }
    Some(blocks)
}

fuzz_target!(|input: &[u8]| {
    let Some((&mode, data)) = input.split_first() else {
        return;
    };
    let size = (mode as usize % 64).min(data.len());
    let (lines, events) = data.split_at(size);
    let mut source = String::new();
    let mut bounds = vec![0];
    for byte in lines {
        source.push_str(["\n", "abc\n", "\r\n", "中🦀\n", "λ\r\n", "_\r_\n"][*byte as usize % 6]);
        bounds.push(source.len());
    }
    source.push_str("tail");
    bounds.push(source.len());
    let mut rows = Vec::new();
    for spec in events.as_chunks::<3>().0.iter().take(64) {
        let lo = spec[0] as usize % (bounds.len() - 1);
        let hi = (lo + 1 + spec[1] as usize % 16).min(bounds.len() - 1);
        let mut value = &source[bounds[lo]..bounds[hi]];
        let mut first = lo + 1;
        let mut offset = (spec[2] & 2 != 0).then_some(bounds[lo]);
        match spec[2] >> 2 {
            0 => first = 0,
            1 => first = usize::MAX,
            2 => offset = Some(usize::MAX),
            3 => offset = Some(bounds[lo] + 1),
            4 => first += 1,
            5 => value = "t",
            6 => value = "",
            7 => value = "wrong\n",
            _ => {}
        }
        rows.push((first, offset, value, spec[2] & 1 != 0));
    }
    let mut bytes = source.as_bytes().to_vec();
    match mode >> 6 {
        1 => bytes.push(0),
        2 => bytes.push(0xf0),
        _ => {}
    }
    let expected = materialize(&bytes, &rows);
    assert_eq!(
        verify_rows::<3>(&bytes, rows.iter().copied()).ok(),
        expected
    );
    assert_eq!(verify_rows::<32>(&bytes, rows).ok(), expected);
});
