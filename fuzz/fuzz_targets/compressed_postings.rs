#![no_main]

use libfuzzer_sys::fuzz_target;
use repo_reaper_inverted_file::{
    compression::{CompressedPostingList, DecodedPosting, decode_postings},
    skips::SkipTable,
};
use repo_reaper_types::DocId;

// Decode into a wider accumulator, independently of the posting reader.
fn word(input: &mut &[u8]) -> Option<u32> {
    let mut wide = 0u64;
    for shift in [0, 7, 14, 21, 28] {
        let (&byte, rest) = input.split_first()?;
        *input = rest;
        wide |= u64::from(byte & 127) << shift;
        if byte < 128 {
            return wide.try_into().ok();
        }
    }
    None
}

fn reference(mut input: &[u8], count: usize) -> Option<Vec<DecodedPosting>> {
    let mut doc = 0u32;
    let mut rows = Vec::new();
    for _ in 0..count {
        doc = doc.checked_add(word(&mut input)?)?;
        let term_freq = word(&mut input)?;
        let mut positions = Vec::new();
        let mut position = 0u32;
        for _ in 0..word(&mut input)? {
            position = position.checked_add(word(&mut input)?)?;
            positions.push(position);
        }
        rows.push(DecodedPosting {
            doc_id: DocId::from_u32(doc),
            term_freq,
            positions,
        });
    }
    Some(rows)
}

fuzz_target!(|data: &[u8]| {
    let &[n, block, ref bytes @ ..] = data else {
        return;
    };
    let count = usize::from(n);
    let block_size = usize::from(block) + 1;
    let expected = reference(bytes, count);
    assert_eq!(decode_postings(bytes, count).ok(), expected);
    let skips = SkipTable::build(bytes, count, block_size);
    assert_eq!(skips.is_ok(), expected.is_some());
    if let Some(rows) = expected {
        let encoded = CompressedPostingList::from_postings(&rows).unwrap();
        assert_eq!(encoded.decode().unwrap(), rows);
        let skips = skips.unwrap();
        assert_eq!(skips.pointers().len(), count.saturating_sub(1) / block_size);
        for pointer in skips.pointers() {
            let mut tail = &bytes[pointer.byte_offset..];
            assert_eq!(pointer.previous_doc_id, rows[pointer.ordinal - 1].doc_id);
            assert_eq!(
                pointer.previous_doc_id.as_u32() + word(&mut tail).unwrap(),
                rows[pointer.ordinal].doc_id.as_u32()
            );
        }
    }
});
