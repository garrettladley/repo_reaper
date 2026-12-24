#![no_main]

use libfuzzer_sys::fuzz_target;
use repo_reaper_search_kernel::{Cursor, PositionList, minimum_span};

fuzz_target!(|bytes: &[u8]| {
    let mut lists: [Vec<u32>; 5] = Default::default();
    for pair in bytes.chunks_exact(2).take(96) {
        let value = u32::from(pair[1]) * 0x0101_0101;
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
});
