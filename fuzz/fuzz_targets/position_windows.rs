#![no_main]

use libfuzzer_sys::fuzz_target;
use repo_reaper_position_kernel::{
    Cursor, PositionList, PositionSlice, minimum_span, pack_run, phrase_and_span,
};

fuzz_target!(|bytes: &[u8]| {
    let mut lists: [Vec<u32>; 5] = Default::default();
    for pair in bytes.as_chunks::<2>().0.iter().take(96) {
        let multiplier = if pair[0] & 128 == 0 { 257 } else { 0x0101_0101 };
        let value = if pair[0] & 64 == 0 {
            u32::from(pair[1]) * multiplier
        } else {
            u32::from(pair[1] & 15)
        };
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
    for (rows, encoded_rows) in mixed.windows(2).zip(encoded.windows(2)) {
        let a = encoded_rows[0].positions();
        let b = encoded_rows[1].positions();
        let hits = a
            .iter()
            .filter(|p| p.checked_add(1).is_some_and(|q| b.contains(&q)))
            .count();
        let span = a
            .iter()
            .flat_map(|&p| b.iter().map(move |&q| p.abs_diff(q)))
            .min()
            .unwrap();
        assert_eq!(phrase_and_span(rows[0], rows[1]), (hits, span));
    }
    assert_eq!(minimum_span(&mut mixed), expected);
});
