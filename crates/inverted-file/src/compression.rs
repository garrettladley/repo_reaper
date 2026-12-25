use repo_reaper_position_kernel::{Word, read_vbyte, vbyte_head};
use repo_reaper_postings::OwnedPostingList;
use repo_reaper_types::DocId;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompressedPostingList {
    bytes: Vec<u8>,
    doc_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedPosting {
    pub doc_id: DocId,
    pub term_freq: u32,
    pub positions: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CompressionError {
    #[error("compressed posting list ended unexpectedly")]
    UnexpectedEof,
    #[error("compressed integer is too large")]
    IntegerOverflow,
    #[error("posting list doc ids are not sorted")]
    UnsortedDocIds,
    #[error("posting positions are not sorted")]
    UnsortedPositions,
    #[error("decoded posting gap overflowed")]
    GapOverflow,
    #[error("a skip block must contain at least one document")]
    EmptyBlock,
}

impl CompressedPostingList {
    pub(crate) fn from_frequencies(rows: &OwnedPostingList) -> Result<Self, CompressionError> {
        let mut bytes = Vec::new();
        append_frequencies(rows, &mut bytes)?;
        Ok(Self {
            bytes,
            doc_count: rows.len(),
        })
    }

    pub fn from_postings(postings: &[DecodedPosting]) -> Result<Self, CompressionError> {
        let mut bytes = Vec::with_capacity(postings.len() * 3);
        let mut previous_doc = 0;

        for posting in postings {
            let doc = posting.doc_id.as_u32();
            if doc < previous_doc {
                return Err(CompressionError::UnsortedDocIds);
            }

            encode_u32(doc - previous_doc, &mut bytes);
            encode_u32(posting.term_freq, &mut bytes);
            encode_u32(
                u32::try_from(posting.positions.len())
                    .map_err(|_| CompressionError::IntegerOverflow)?,
                &mut bytes,
            );

            let mut previous_position = 0;
            for &position in &posting.positions {
                if position < previous_position {
                    return Err(CompressionError::UnsortedPositions);
                }
                encode_u32(position - previous_position, &mut bytes);
                previous_position = position;
            }

            previous_doc = doc;
        }

        Ok(Self {
            bytes,
            doc_count: postings.len(),
        })
    }

    pub fn decode(&self) -> Result<Vec<DecodedPosting>, CompressionError> {
        decode_postings(&self.bytes, self.doc_count)
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn doc_count(&self) -> usize {
        self.doc_count
    }
}

/// The separate frequency-only export omits positions. Write directly to
/// the final buffer and collect the lexicon statistic in the same traversal.
pub(crate) fn append_frequencies(
    rows: &OwnedPostingList,
    bytes: &mut Vec<u8>,
) -> Result<usize, CompressionError> {
    bytes.reserve(rows.len() * 3);
    let mut previous = 0u32;
    let mut total = 0usize;
    for (id, posting) in rows {
        let doc = id.as_u32();
        let tf =
            u32::try_from(posting.term_freq()).map_err(|_| CompressionError::IntegerOverflow)?;
        total = total
            .checked_add(tf as usize)
            .ok_or(CompressionError::IntegerOverflow)?;
        // OwnedPostingList maintains strictly increasing document IDs.
        encode_u32(doc - previous, bytes);
        encode_u32(tf, bytes);
        bytes.push(0);
        previous = doc;
    }
    Ok(total)
}

#[inline]
pub fn encode_u32(mut value: u32, out: &mut Vec<u8>) {
    loop {
        let (byte, rest) = vbyte_head(value);
        out.push(byte);
        if rest == 0 {
            return;
        }
        value = rest;
    }
}

#[inline]
pub fn decode_u32(bytes: &[u8], offset: &mut usize) -> Result<u32, CompressionError> {
    let (end, word) = read_vbyte(bytes, *offset);
    *offset = end;
    match word {
        Word::Value(value) => Ok(value),
        Word::Truncated => Err(CompressionError::UnexpectedEof),
        Word::Overflow => Err(CompressionError::IntegerOverflow),
    }
}

#[inline(always)]
pub(crate) fn decode_header(
    bytes: &[u8],
    offset: &mut usize,
) -> Result<(u32, u32, u32), CompressionError> {
    if let Some(header) = repo_reaper_position_kernel::short_posting(bytes, *offset) {
        *offset += 3;
        return Ok(header);
    }
    read_long_header(bytes, offset)
}

#[inline(never)]
fn read_long_header(bytes: &[u8], offset: &mut usize) -> Result<(u32, u32, u32), CompressionError> {
    Ok((
        decode_u32(bytes, offset)?,
        decode_u32(bytes, offset)?,
        decode_u32(bytes, offset)?,
    ))
}

pub fn decode_postings(
    bytes: &[u8],
    doc_count: usize,
) -> Result<Vec<DecodedPosting>, CompressionError> {
    // Even zero-frequency documents require a gap, a frequency and a count.
    if doc_count > bytes.len() / 3 {
        return Err(CompressionError::UnexpectedEof);
    }
    let mut offset = 0;
    let mut previous_doc = 0u32;
    let mut postings = Vec::with_capacity(doc_count);

    for _ in 0..doc_count {
        let (doc_gap, term_freq, count) = decode_header(bytes, &mut offset)?;
        let doc = previous_doc
            .checked_add(doc_gap)
            .ok_or(CompressionError::GapOverflow)?;
        let position_count = count as usize;
        if position_count > bytes.len() - offset {
            return Err(CompressionError::UnexpectedEof);
        }
        let mut positions = Vec::with_capacity(position_count);
        let mut previous_position = 0u32;

        for _ in 0..position_count {
            let position_gap = decode_u32(bytes, &mut offset)?;
            let position = previous_position
                .checked_add(position_gap)
                .ok_or(CompressionError::GapOverflow)?;
            positions.push(position);
            previous_position = position;
        }

        postings.push(DecodedPosting {
            doc_id: DocId::from_u32(doc),
            term_freq,
            positions,
        });
        previous_doc = doc;
    }

    Ok(postings)
}

#[cfg(test)]
mod tests {
    use repo_reaper_postings::{OwnedPostingList, TermDocument};
    use repo_reaper_types::DocId;

    use super::{
        CompressedPostingList, CompressionError, DecodedPosting, decode_postings, decode_u32,
        encode_u32,
    };
    use crate::skips::SkipTable;

    quickcheck::quickcheck! {
        fn frequency_only_has_the_same_wire_format(data: Vec<(u32, u32)>) -> bool {
            let rows: OwnedPostingList = data.into_iter().map(|(id, tf)|
                (DocId::from_u32(id), TermDocument::unfielded(0, tf as usize))).collect();
            let expected = (&rows).into_iter().map(|(doc_id, row)| DecodedPosting {
                doc_id,
                term_freq: row.term_freq() as u32,
                positions: Vec::new(),
            }).collect::<Vec<_>>();
            let encoded = CompressedPostingList::from_frequencies(&rows);
            if expected.iter().map(|p| u64::from(p.term_freq)).sum::<u64>() > usize::MAX as u64 {
                return encoded == Err(CompressionError::IntegerOverflow);
            }
            let encoded = encoded.unwrap();
            encoded == CompressedPostingList::from_postings(&expected).unwrap()
                && encoded.decode().unwrap() == expected
        }

        fn word_matches_wide_decoder(data: Vec<u8>, start: u8) -> bool {
            let start = usize::from(start);
            let mut end = start;
            let actual = decode_u32(&data, &mut end);
            let mut value = 0u64;
            for i in 0..5 {
                let Some(&byte) = data.get(start + i) else {
                    return actual == Err(CompressionError::UnexpectedEof) && end == start + i;
                };
                value |= u64::from(byte & 0x7f) << (7 * i);
                if byte < 0x80 {
                    return actual == u32::try_from(value).map_err(|_| CompressionError::IntegerOverflow)
                        && end == start + i + 1;
                }
            }
            actual == Err(CompressionError::IntegerOverflow) && end == start + 5
        }

        fn variable_bytes_round_trip(values: Vec<u32>) -> bool {
            let mut bytes = Vec::new();
            for &v in &values { encode_u32(v, &mut bytes); }
            let mut end = 0;
            values.into_iter().all(|v| decode_u32(&bytes, &mut end) == Ok(v)) && end == bytes.len()
        }

        fn skip_table_validates_the_same_gaps(bytes: Vec<u8>, n: u8, block: u8) -> bool {
            let n = usize::from(n) % (bytes.len() / 3 + 2);
            SkipTable::build(&bytes, n, usize::from(block) + 1).is_ok()
                == decode_postings(&bytes, n).is_ok()
        }
    }

    #[test]
    fn rejects_overlong_payloads_and_impossible_counts() {
        for last in 16..=255 {
            let mut offset = 0;
            assert_eq!(
                decode_u32(&[255, 255, 255, 255, last, 0], &mut offset),
                Err(CompressionError::IntegerOverflow)
            );
            assert_eq!(offset, 5);
        }
        assert_eq!(
            decode_postings(&[], usize::MAX),
            Err(CompressionError::UnexpectedEof)
        );
        let positions = [1, 1, 255, 255, 255, 255, 15];
        assert_eq!(
            decode_postings(&positions, 1),
            Err(CompressionError::UnexpectedEof)
        );
        assert_eq!(
            SkipTable::build(&[], 0, 0),
            Err(CompressionError::EmptyBlock)
        );
        for (words, count) in [
            (vec![u32::MAX, 1, 0, 1, 1, 0], 2),
            (vec![1, 1, 2, u32::MAX, 1], 1),
        ] {
            let mut bytes = Vec::new();
            for word in words {
                encode_u32(word, &mut bytes);
            }
            assert_eq!(
                decode_postings(&bytes, count),
                Err(CompressionError::GapOverflow)
            );
            assert_eq!(
                SkipTable::build(&bytes, count, 1),
                Err(CompressionError::GapOverflow)
            );
        }
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn wide_frequency_cannot_be_silently_truncated() {
        let rows = OwnedPostingList::new(vec![(
            DocId::from_u32(1),
            TermDocument::unfielded(0, 1 << 32),
        )]);
        assert_eq!(
            CompressedPostingList::from_frequencies(&rows),
            Err(CompressionError::IntegerOverflow)
        );
    }

    #[test]
    fn vbyte_round_trips_multi_byte_values() {
        let mut bytes = Vec::new();
        for value in [0, 1, 127, 128, 16_384, u32::MAX] {
            encode_u32(value, &mut bytes);
        }

        let mut offset = 0;
        for value in [0, 1, 127, 128, 16_384, u32::MAX] {
            assert_eq!(decode_u32(&bytes, &mut offset).unwrap(), value);
        }
    }

    #[test]
    fn compressed_postings_round_trip_doc_gaps_and_position_gaps() {
        let postings = vec![
            DecodedPosting {
                doc_id: DocId::from_u32(3),
                term_freq: 2,
                positions: vec![1, 4],
            },
            DecodedPosting {
                doc_id: DocId::from_u32(10),
                term_freq: 1,
                positions: vec![8],
            },
        ];

        let compressed = CompressedPostingList::from_postings(&postings).unwrap();

        assert_eq!(compressed.decode().unwrap(), postings);
    }

    #[test]
    fn malformed_vbyte_fails_without_panic() {
        let mut offset = 0;

        assert_eq!(
            decode_u32(&[0x80], &mut offset).unwrap_err(),
            CompressionError::UnexpectedEof
        );
    }
}
