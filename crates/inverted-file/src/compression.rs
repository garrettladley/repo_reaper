//! Variable-length integers and the posting list format built from them.
//!
//! ```
//! use repo_reaper_inverted_file::compression::{decode_postings, encode_u32};
//!
//! // One posting: document 300, frequency 2, no positions.
//! let mut bytes = Vec::new();
//! for value in [300, 2, 0] {
//!     encode_u32(value, &mut bytes);
//! }
//! let postings = decode_postings(&bytes, 1)?;
//! assert_eq!(postings[0].doc_id.as_u32(), 300);
//! assert_eq!(postings[0].term_freq, 2);
//! # Ok::<(), repo_reaper_inverted_file::compression::CompressionError>(())
//! ```

use repo_reaper_position_kernel::{Word, read_vbyte, vbyte_head};
use repo_reaper_postings::OwnedPostingList;
use repo_reaper_types::DocId;

/// One term's postings, delta-encoded as variable-length integers.
///
/// Each document is stored as three integers followed by its positions:
///
/// 1. the gap from the previous document ID (the first gap is the ID itself),
/// 2. the term frequency,
/// 3. the number of positions,
/// 4. one gap per position, starting again from zero for each document.
///
/// [`encode_u32`] describes the integer format. The bytes do not include the
/// document count, so keep [`doc_count`](Self::doc_count) next to them.
///
/// ```
/// use repo_reaper_inverted_file::compression::{CompressedPostingList, DecodedPosting};
/// use repo_reaper_types::DocId;
///
/// let postings = [
///     DecodedPosting { doc_id: DocId::from_u32(3), term_freq: 2, positions: vec![1, 4] },
///     DecodedPosting { doc_id: DocId::from_u32(10), term_freq: 1, positions: vec![8] },
/// ];
/// let list = CompressedPostingList::from_postings(&postings)?;
///
/// // Document 10 is stored as a gap of 7, and position 4 as a gap of 3.
/// assert_eq!(list.bytes(), [3, 2, 2, 1, 3, 7, 1, 1, 8]);
/// assert_eq!(list.decode()?, postings);
/// # Ok::<(), repo_reaper_inverted_file::compression::CompressionError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompressedPostingList {
    bytes: Vec<u8>,
    doc_count: usize,
}

/// One document's occurrences of a term, in uncompressed form.
///
/// A frequency-only posting has a `term_freq` and no positions. The codec stores
/// the two independently and never checks that they agree.
///
/// ```
/// use repo_reaper_inverted_file::compression::{DecodedPosting, decode_postings};
/// use repo_reaper_types::DocId;
///
/// let frequency_only = DecodedPosting {
///     doc_id: DocId::from_u32(5),
///     term_freq: 3,
///     positions: Vec::new(),
/// };
/// assert_eq!(decode_postings(&[5, 3, 0], 1)?, [frequency_only]);
/// # Ok::<(), repo_reaper_inverted_file::compression::CompressionError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedPosting {
    /// Document that contains the term.
    pub doc_id: DocId,
    /// Number of times the term occurs in the document.
    pub term_freq: u32,
    /// Positions in non-decreasing order. Empty for frequency-only postings.
    pub positions: Vec<u32>,
}

/// Why a posting list could not be encoded, decoded or divided into skip blocks.
///
/// ```
/// use repo_reaper_inverted_file::compression::{CompressionError, decode_postings};
///
/// // The second document is missing.
/// let error = decode_postings(&[5, 3, 0], 2).unwrap_err();
/// assert_eq!(error, CompressionError::UnexpectedEof);
/// assert_eq!(error.to_string(), "compressed posting list ended unexpectedly");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CompressionError {
    /// The bytes end before the promised data, or a stored byte range lies outside the file.
    #[error("compressed posting list ended unexpectedly")]
    UnexpectedEof,
    /// A decoded integer, a frequency, a position count or a total frequency is out of range.
    #[error("compressed integer is too large")]
    IntegerOverflow,
    /// A document ID passed to the encoder is lower than the one before it.
    #[error("posting list doc ids are not sorted")]
    UnsortedDocIds,
    /// A position passed to the encoder is lower than the one before it in the same document.
    #[error("posting positions are not sorted")]
    UnsortedPositions,
    /// Adding a decoded gap to the previous document ID or position exceeds `u32::MAX`.
    #[error("decoded posting gap overflowed")]
    GapOverflow,
    /// The requested skip block size is zero.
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

    /// Encodes postings, including their positions.
    ///
    /// Document IDs must be in non-decreasing order, and so must the positions
    /// within each document. Repeated values are accepted as a gap of zero.
    ///
    /// # Errors
    ///
    /// Returns [`CompressionError::UnsortedDocIds`] or
    /// [`CompressionError::UnsortedPositions`] when a value is lower than the one
    /// before it, and [`CompressionError::IntegerOverflow`] when a document has more
    /// than `u32::MAX` positions.
    ///
    /// ```
    /// use repo_reaper_inverted_file::compression::{
    ///     CompressedPostingList, CompressionError, DecodedPosting,
    /// };
    /// use repo_reaper_types::DocId;
    ///
    /// let posting = |id| DecodedPosting {
    ///     doc_id: DocId::from_u32(id),
    ///     term_freq: 1,
    ///     positions: vec![0],
    /// };
    /// let list = CompressedPostingList::from_postings(&[posting(2), posting(6)])?;
    /// assert_eq!(list.bytes(), [2, 1, 1, 0, 4, 1, 1, 0]);
    ///
    /// let unsorted = CompressedPostingList::from_postings(&[posting(6), posting(2)]);
    /// assert_eq!(unsorted, Err(CompressionError::UnsortedDocIds));
    /// # Ok::<(), CompressionError>(())
    /// ```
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

    /// Decodes every posting, in the order it was encoded.
    ///
    /// A list built by this crate always decodes, so an error here means a bug
    /// rather than bad input.
    ///
    /// ```
    /// use repo_reaper_inverted_file::compression::{CompressedPostingList, DecodedPosting};
    /// use repo_reaper_types::DocId;
    ///
    /// let postings = vec![DecodedPosting {
    ///     doc_id: DocId::from_u32(300),
    ///     term_freq: 2,
    ///     positions: vec![7, 900],
    /// }];
    /// let list = CompressedPostingList::from_postings(&postings)?;
    /// assert_eq!(list.decode()?, postings);
    /// # Ok::<(), repo_reaper_inverted_file::compression::CompressionError>(())
    /// ```
    pub fn decode(&self) -> Result<Vec<DecodedPosting>, CompressionError> {
        decode_postings(&self.bytes, self.doc_count)
    }

    /// Returns the encoded postings, ready for [`decode_postings`] or
    /// [`SkipTable::build`](crate::skips::SkipTable::build).
    ///
    /// ```
    /// use repo_reaper_inverted_file::compression::{CompressedPostingList, DecodedPosting};
    /// use repo_reaper_types::DocId;
    ///
    /// let list = CompressedPostingList::from_postings(&[DecodedPosting {
    ///     doc_id: DocId::from_u32(4),
    ///     term_freq: 9,
    ///     positions: Vec::new(),
    /// }])?;
    /// // Document gap, frequency, position count.
    /// assert_eq!(list.bytes(), [4, 9, 0]);
    /// # Ok::<(), repo_reaper_inverted_file::compression::CompressionError>(())
    /// ```
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the number of encoded postings, which the decoder needs alongside
    /// the bytes.
    ///
    /// ```
    /// use repo_reaper_inverted_file::compression::{
    ///     CompressedPostingList, DecodedPosting, decode_postings,
    /// };
    /// use repo_reaper_types::DocId;
    ///
    /// let postings = [1, 2, 3].map(|id| DecodedPosting {
    ///     doc_id: DocId::from_u32(id),
    ///     term_freq: 1,
    ///     positions: Vec::new(),
    /// });
    /// let list = CompressedPostingList::from_postings(&postings)?;
    /// assert_eq!(list.doc_count(), 3);
    /// assert_eq!(decode_postings(list.bytes(), list.doc_count())?, postings);
    /// # Ok::<(), repo_reaper_inverted_file::compression::CompressionError>(())
    /// ```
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

/// Appends `value` to `out` as a variable-length integer of 1 to 5 bytes.
///
/// Each byte holds 7 bits, lowest first. The high bit is set on every byte
/// except the last, so values below 128 take one byte.
///
/// ```
/// use repo_reaper_inverted_file::compression::encode_u32;
///
/// let mut bytes = Vec::new();
/// encode_u32(5, &mut bytes);
/// encode_u32(300, &mut bytes); // 300 = 44 + 2 * 128
/// assert_eq!(bytes, [5, 44 | 0x80, 2]);
/// ```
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

/// Reads one integer written by [`encode_u32`], starting at `*offset`.
///
/// `offset` moves past the bytes that were read, even on failure.
///
/// # Errors
///
/// Returns [`CompressionError::UnexpectedEof`] if the bytes run out before the
/// integer ends, and [`CompressionError::IntegerOverflow`] if it does not fit in
/// a `u32`. No more than five bytes are read.
///
/// ```
/// use repo_reaper_inverted_file::compression::{CompressionError, decode_u32};
///
/// let bytes = [5, 44 | 0x80, 2];
/// let mut offset = 0;
/// assert_eq!(decode_u32(&bytes, &mut offset), Ok(5));
/// assert_eq!(decode_u32(&bytes, &mut offset), Ok(300));
/// assert_eq!(offset, 3);
/// assert_eq!(decode_u32(&bytes, &mut offset), Err(CompressionError::UnexpectedEof));
/// ```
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

/// Decodes the first `doc_count` postings from `bytes`.
///
/// See [`CompressedPostingList`] for the format. Bytes after the last requested
/// posting are ignored.
///
/// # Errors
///
/// Returns [`CompressionError::UnexpectedEof`] if the bytes hold fewer than
/// `doc_count` postings, [`CompressionError::IntegerOverflow`] if an integer does
/// not fit in a `u32`, and [`CompressionError::GapOverflow`] if a document ID or
/// position does not.
///
/// ```
/// use repo_reaper_inverted_file::compression::decode_postings;
///
/// // Document 3 has positions 1 and 4. Document 10 has a frequency only.
/// let postings = decode_postings(&[3, 2, 2, 1, 3, 7, 1, 0], 2)?;
/// assert_eq!(postings[0].doc_id.as_u32(), 3);
/// assert_eq!(postings[0].positions, [1, 4]);
/// assert_eq!(postings[1].doc_id.as_u32(), 10);
/// assert_eq!(postings[1].term_freq, 1);
/// # Ok::<(), repo_reaper_inverted_file::compression::CompressionError>(())
/// ```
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
