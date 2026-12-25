#![no_main]

use libfuzzer_sys::fuzz_target;
use repo_reaper_position_kernel::{
    count_first, hit_width, pack_run, prepend_hit, short_header, transpose_pair,
};
use repo_reaper_postings::TermDocument;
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
        assert!(!row.in_opening_content());
        return;
    }
    assert!(fields.windows(2).all(|w| w[0].0 < w[1].0));
    let mut total = 0u128;
    let mut frequency = 0u128;
    let mut early = false;
    for (field, count, length) in fields {
        let run = row.field_positions(field).unwrap();
        let positions = run.positions();
        early |= field == DocumentField::Content && positions.iter().any(|&p| p < 32);
        assert!(
            run.gaps()
                .iter()
                .copied()
                .eq(positions.windows(2).map(|p| p[1] - p[0]))
        );
        assert_eq!(run.gap_count() + 1, count);
        assert_eq!(positions.len(), count);
        assert_eq!(row.field_term_freq(field), count);
        assert_eq!(row.field_length(field), length);
        assert!(positions.windows(2).all(|w| w[0] < w[1]));
        assert!(positions.iter().all(|&i| (i as usize) < length));
        total += length as u128;
        frequency += count as u128;
    }
    assert!(total <= row.length() as u128);
    assert_eq!(row.in_opening_content(), early);
    assert_eq!(frequency, row.term_freq() as u128);
}

fuzz_target!(|input: &[u8]| {
    check(input);
    // Generate valid compact inputs too. Sorted field IDs and bounded
    // positions are rare in arbitrary byte sequences.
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
        let bytes = postcard::to_stdvec(&(0u8, length, count_first(word))).unwrap();
        let row = postcard::from_bytes::<TermDocument>(&bytes).unwrap();
        for (field, len, pos) in expected {
            assert_eq!(row.field_length(field), len);
            assert_eq!(row.field_positions(field).unwrap().first(), pos);
        }
        check(&bytes);

        // Three fields with independent extents, including the transition
        // between 13-bit offsets and the normal packed representation.
        if let Some(triple) = tail.get(..12) {
            let mut words = Vec::with_capacity(6);
            let mut expected = Vec::with_capacity(3);
            let mut length = 0usize;
            for (i, bytes) in triple.as_chunks::<4>().0.iter().enumerate() {
                let field = usize::from(head % 8) + i;
                let mask = if head & 8 == 0 { 8191 } else { 65535 };
                let last = u32::from(u16::from_le_bytes([bytes[0], bytes[1]])) & mask;
                let pos = u32::from(u16::from_le_bytes([bytes[2], bytes[3]])) % (last + 1);
                let header = short_header(field as u32, last, 0).unwrap();
                words.extend([transpose_pair(header), transpose_pair(pos)]);
                length += last as usize + 1;
                expected.push((DocumentField::ALL[field], last as usize + 1, pos));
            }
            let bytes = postcard::to_stdvec(&(1u8, length, words)).unwrap();
            let row = postcard::from_bytes::<TermDocument>(&bytes).unwrap();
            assert_eq!(postcard::to_stdvec(&row).unwrap(), bytes);
            for (field, len, pos) in expected {
                assert_eq!(row.field_length(field), len);
                assert_eq!(row.field_positions(field).unwrap().first(), pos);
            }
            check(&bytes);
        }

        let mut values = vec![u32::from(*head)];
        values.extend(tail.iter().take(254).map(|&b| u32::from(b) + 1));
        let n = values.len();
        let last = values.iter().sum::<u32>();
        let key = short_header(0, last, n as u32 - 1).unwrap();
        let end = pack_run(&mut values, 0);
        let words: Vec<_> = std::iter::once(key)
            .chain(values[..end].iter().copied())
            .map(transpose_pair)
            .collect();
        let bytes = postcard::to_stdvec(&(1u8, last as usize + 1, words)).unwrap();
        let row = postcard::from_bytes::<TermDocument>(&bytes).unwrap();
        let run = row.field_positions(DocumentField::FileName).unwrap();
        assert_eq!(row.term_freq(), n);
        assert_eq!(run.positions().last(), Some(&last));
        check(&bytes);
    }
});
