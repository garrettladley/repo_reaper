#![no_main]

use libfuzzer_sys::fuzz_target;
use repo_reaper_index::TermDocument;
use repo_reaper_search_kernel::{hit_width, prepend_hit};
use repo_reaper_types::DocumentField;

fn check(input: &[u8]) {
    let Ok((row, _)) = postcard::take_from_bytes::<TermDocument>(input) else {
        return;
    };
    let bytes = postcard::to_stdvec(&row).unwrap();
    assert_eq!(postcard::from_bytes::<TermDocument>(&bytes).unwrap(), row);
    let fields = row.matched_fields().collect::<Vec<_>>();
    let summaries = row.matched_fields().fold(Vec::new(), |mut rows, summary| {
        rows.push(summary);
        rows
    });
    assert_eq!(fields, summaries);
    assert_eq!(row.is_fielded(), !fields.is_empty());
    assert_eq!(
        row.in_file_name(),
        fields
            .first()
            .is_some_and(|f| f.0 == DocumentField::FileName)
    );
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
    assert!(total <= row.length() as u128);
    assert_eq!(frequency, row.term_freq() as u128);
}

fuzz_target!(|input: &[u8]| {
    check(input);
    // Generate valid compact inputs too. The high count makes a random
    // valid varint rare, especially with sorted IDs and bounded positions.
    if let [head, tail @ ..] = input {
        let count = 1 + head % 3;
        let width = hit_width(u32::from(count)).unwrap();
        let mut word = u64::from(count);
        let mut length = 0usize;
        let mut expected = Vec::new();
        for i in (0..count).rev() {
            let field = head / 3 % 8 + i;
            let last = u32::from(tail.get(i as usize).copied().unwrap_or(0));
            let pos = u32::from(tail.get(i as usize + 3).copied().unwrap_or(0)) % (last + 1);
            word = prepend_hit(width, u32::from(field), last, pos, word).unwrap();
            length += last as usize + 1;
            expected.push((DocumentField::ALL[field as usize], last as usize + 1, pos));
        }
        // Length, term frequency, Inline discriminant, payload.
        let bytes = postcard::to_stdvec(&(length, usize::from(count), 0u8, word)).unwrap();
        let row = postcard::from_bytes::<TermDocument>(&bytes).unwrap();
        for (field, len, pos) in expected {
            assert_eq!(row.field_length(field), len);
            assert_eq!(row.field_positions(field).unwrap().first(), pos);
        }
        check(&bytes);
    }
});
