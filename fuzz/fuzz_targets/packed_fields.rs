#![no_main]

use libfuzzer_sys::fuzz_target;
use repo_reaper_index::TermDocument;

fuzz_target!(|input: &[u8]| {
    let Ok((row, _)) = postcard::take_from_bytes::<TermDocument>(input) else {
        return;
    };
    let bytes = postcard::to_stdvec(&row).unwrap();
    assert_eq!(postcard::from_bytes::<TermDocument>(&bytes).unwrap(), row);
    let fields = row.matched_fields().collect::<Vec<_>>();
    assert_eq!(row.is_fielded(), !fields.is_empty());
    if fields.is_empty() {
        return;
    }
    assert!(fields.windows(2).all(|w| w[0].0 < w[1].0));
    let mut total = 0u128;
    let mut frequency = 0u128;
    for (field, count, length) in fields {
        let run = row.field_positions(field).unwrap();
        let positions = run.positions();
        assert_eq!(positions.len(), count);
        assert_eq!(row.field_term_freq(field), count);
        assert_eq!(row.field_length(field), length);
        assert!(positions.windows(2).all(|w| w[0] < w[1]));
        assert!(positions.iter().all(|&i| (i as usize) < length));
        total += length as u128;
        frequency += count as u128;
    }
    assert!(total <= row.length as u128);
    assert_eq!(frequency, row.term_freq as u128);
});
