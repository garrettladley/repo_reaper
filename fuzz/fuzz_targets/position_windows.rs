#![no_main]

use libfuzzer_sys::fuzz_target;
use repo_reaper_search_kernel::{Cursor, PositionList, PositionSlice, minimum_span, pack_run};

fuzz_target!(|bytes: &[u8]| {
    let mut lists: [Vec<u32>; 5] = Default::default();
    for pair in bytes.chunks_exact(2).take(96) {
        let multiplier = if pair[0] & 128 == 0 { 257 } else { 0x0101_0101 };
        let value = u32::from(pair[1]) * multiplier;
        lists[usize::from(pair[0]) % 5].push(value);
    }
    for row in &mut lists {
        row.sort_unstable();
    }
    let encoded: Vec<_> = lists
        .iter()
        .filter_map(|row| PositionList::from_positions(row))
        .collect();
    let mut cursors: Vec<_> = encoded.iter().map(Cursor::new).collect();
    let expected = lists
        .iter()
        .flatten()
        .filter_map(|&start| {
            let mut stop = start;
            for row in lists.iter().filter(|row| !row.is_empty()) {
                stop = stop.max(*row.iter().find(|&&x| x >= start)?);
            }
            Some(stop - start)
        })
        .min();
    assert_eq!(minimum_span(&mut cursors), expected);

    // Mix the two position encodings in the same query.
    let packed: Vec<_> = encoded
        .iter()
        .map(|row| {
            let mut values = vec![row.first()];
            values.extend_from_slice(row.gaps());
            if values.iter().any(|&v| v > u32::from(u16::MAX)) {
                return None;
            }
            let count = values.len();
            let end = pack_run(&mut values, 0);
            values.truncate(end);
            Some((values, count))
        })
        .collect();
    let mut mixed: Vec<_> = encoded
        .iter()
        .zip(&packed)
        .map(|(row, words)| match words {
            None => Cursor::new(row),
            Some((data, n)) => {
                let view = PositionSlice::from_pairs(data, *n).unwrap();
                assert_eq!(view, row.as_slice());
                Cursor::from_slice(view)
            }
        })
        .collect();
    assert_eq!(minimum_span(&mut mixed), expected);
});
