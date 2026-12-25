//! Skip tables for compressed postings, and a comparison of list intersection
//! with and without skipping.
//!
//! ```
//! use repo_reaper_inverted_file::skips::SkipTable;
//!
//! // Eight frequency-only postings for documents 0, 2, 4, ... 14.
//! let mut encoded = vec![0, 1, 0];
//! encoded.extend([2, 1, 0].repeat(7));
//! let skips = SkipTable::build(&encoded, 8, 4)?;
//!
//! // Decoding can start at the fifth posting, 12 bytes in.
//! assert_eq!(skips.pointers()[0].ordinal, 4);
//! assert_eq!(skips.pointers()[0].byte_offset, 12);
//! # Ok::<(), repo_reaper_inverted_file::compression::CompressionError>(())
//! ```

use repo_reaper_types::DocId;

use crate::compression::{CompressionError, decode_header, decode_u32};

/// A place where decoding can resume in the middle of a posting list.
///
/// It marks the start of a block. To resume, decode from `byte_offset` and add
/// the first document gap to `previous_doc_id`.
///
/// ```
/// use repo_reaper_inverted_file::skips::SkipTable;
///
/// // Eight frequency-only postings for documents 0, 2, 4, ... 14.
/// let mut encoded = vec![0, 1, 0];
/// encoded.extend([2, 1, 0].repeat(7));
/// let pointer = SkipTable::build(&encoded, 8, 3)?.pointers()[0];
///
/// assert_eq!(pointer.ordinal, 3);
/// assert_eq!(pointer.byte_offset, 9);
/// // The fourth posting is document 6: the previous ID plus the stored gap.
/// let gap = u32::from(encoded[pointer.byte_offset]);
/// assert_eq!(pointer.previous_doc_id.as_u32() + gap, 6);
/// # Ok::<(), repo_reaper_inverted_file::compression::CompressionError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkipPointer {
    /// Last document before the block, always equal to `previous_doc_id`. It is not
    /// the first document of the block.
    pub target_doc_id: DocId,
    /// Offset of the block's first posting, in bytes from the start of the list.
    pub byte_offset: usize,
    /// 0-based index of the block's first posting, a multiple of the block size.
    pub ordinal: usize,
    /// Last document before the block, to which the block's first gap is added.
    pub previous_doc_id: DocId,
}

/// Entry points into a compressed posting list, one per block after the first.
///
/// The first block needs no pointer because it starts at byte zero.
///
/// ```
/// use repo_reaper_inverted_file::skips::SkipTable;
///
/// // Eight frequency-only postings for documents 0, 2, 4, ... 14.
/// let mut encoded = vec![0, 1, 0];
/// encoded.extend([2, 1, 0].repeat(7));
/// let skips = SkipTable::build(&encoded, 8, 3)?;
///
/// let ordinals: Vec<_> = skips.pointers().iter().map(|pointer| pointer.ordinal).collect();
/// assert_eq!(ordinals, [3, 6]);
/// # Ok::<(), repo_reaper_inverted_file::compression::CompressionError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkipTable {
    pointers: Vec<SkipPointer>,
    block_size: usize,
}

/// Number of ID pairs compared while intersecting two lists.
///
/// The look-ahead reads made while skipping are not counted, so
/// `inspected_with_skips` understates the work of the skipping strategy.
///
/// ```
/// use repo_reaper_inverted_file::skips::intersect_doc_ids_with_optional_skips;
/// use repo_reaper_types::DocId;
///
/// let left: Vec<_> = (0..100).map(DocId::from_u32).collect();
/// let right = [DocId::from_u32(90)];
/// let (_, stats) = intersect_doc_ids_with_optional_skips(&left, &right, true);
///
/// // One step at a time visits IDs 0 to 90. Skipping visits 0, then 81 to 90.
/// assert_eq!(stats.inspected_without_skips, 91);
/// assert_eq!(stats.inspected_with_skips, 11);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntersectionStats {
    /// Pairs compared when advancing one ID at a time.
    pub inspected_without_skips: usize,
    /// Pairs compared when skipping. Equals the other count if skips were disabled.
    pub inspected_with_skips: usize,
}

impl SkipTable {
    /// Scans the first `doc_count` postings of `encoded` and records the start of
    /// every block of `block_size` postings after the first.
    ///
    /// `encoded` uses the format of
    /// [`CompressedPostingList`](crate::compression::CompressedPostingList).
    /// Positions are read and discarded. A list with at most `block_size` postings
    /// has no pointers.
    ///
    /// # Errors
    ///
    /// Returns [`CompressionError::EmptyBlock`] if `block_size` is zero. Damaged
    /// postings fail as in
    /// [`decode_postings`](crate::compression::decode_postings).
    ///
    /// ```
    /// use repo_reaper_inverted_file::compression::CompressionError;
    /// use repo_reaper_inverted_file::skips::SkipTable;
    ///
    /// // Eight frequency-only postings for documents 0, 2, 4, ... 14.
    /// let mut encoded = vec![0, 1, 0];
    /// encoded.extend([2, 1, 0].repeat(7));
    /// let skips = SkipTable::build(&encoded, 8, 4)?;
    /// assert_eq!(skips.pointers().len(), 1);
    /// assert_eq!(skips.pointers()[0].byte_offset, 12);
    ///
    /// assert_eq!(SkipTable::build(&encoded, 8, 0), Err(CompressionError::EmptyBlock));
    /// # Ok::<(), CompressionError>(())
    /// ```
    pub fn build(
        encoded: &[u8],
        doc_count: usize,
        block_size: usize,
    ) -> Result<Self, CompressionError> {
        if block_size == 0 {
            return Err(CompressionError::EmptyBlock);
        }
        if doc_count > encoded.len() / 3 {
            return Err(CompressionError::UnexpectedEof);
        }
        let mut pointers = Vec::with_capacity(doc_count.saturating_sub(1) / block_size);
        let mut offset = 0;
        let mut previous_doc = 0u32;
        let mut next_block = block_size;

        for ordinal in 0..doc_count {
            if ordinal == next_block {
                next_block = next_block.saturating_add(block_size);
                pointers.push(SkipPointer {
                    target_doc_id: DocId::from_u32(previous_doc),
                    byte_offset: offset,
                    ordinal,
                    previous_doc_id: DocId::from_u32(previous_doc),
                });
            }

            let (doc_gap, _, position_count) = decode_header(encoded, &mut offset)?;
            previous_doc = previous_doc
                .checked_add(doc_gap)
                .ok_or(CompressionError::GapOverflow)?;
            let mut position = 0u32;
            for _ in 0..position_count {
                let gap = decode_u32(encoded, &mut offset)?;
                position = position
                    .checked_add(gap)
                    .ok_or(CompressionError::GapOverflow)?;
            }
        }

        Ok(Self {
            pointers,
            block_size,
        })
    }

    /// Returns the block starts in list order, without the first block.
    ///
    /// ```
    /// use repo_reaper_inverted_file::skips::SkipTable;
    ///
    /// // Eight frequency-only postings for documents 0, 2, 4, ... 14.
    /// let mut encoded = vec![0, 1, 0];
    /// encoded.extend([2, 1, 0].repeat(7));
    /// let skips = SkipTable::build(&encoded, 8, 3)?;
    ///
    /// let offsets: Vec<_> = skips.pointers().iter().map(|pointer| pointer.byte_offset).collect();
    /// assert_eq!(offsets, [9, 18]);
    /// # Ok::<(), repo_reaper_inverted_file::compression::CompressionError>(())
    /// ```
    pub fn pointers(&self) -> &[SkipPointer] {
        &self.pointers
    }

    /// Returns the number of postings per block. The last block may be shorter.
    ///
    /// ```
    /// use repo_reaper_inverted_file::skips::SkipTable;
    ///
    /// // Two postings, for documents 4 and 6.
    /// let skips = SkipTable::build(&[4, 1, 0, 2, 1, 0], 2, 128)?;
    /// assert_eq!(skips.block_size(), 128);
    /// assert!(skips.pointers().is_empty());
    /// # Ok::<(), repo_reaper_inverted_file::compression::CompressionError>(())
    /// ```
    pub fn block_size(&self) -> usize {
        self.block_size
    }
}

/// Returns the IDs present in both lists, in ascending order, and the number of
/// comparisons made.
///
/// Both lists must be strictly ascending. This is not checked, and unsorted input
/// can lose matches. `use_skips` changes the comparison count, not the matches.
///
/// With `use_skips`, the list that is behind jumps ahead in blocks of about the
/// square root of the longer list's length. The one-step intersection also runs, to
/// provide [`IntersectionStats::inspected_without_skips`], so this measures the
/// strategy rather than saving time. It does not use a [`SkipTable`].
///
/// ```
/// use repo_reaper_inverted_file::skips::intersect_doc_ids_with_optional_skips;
/// use repo_reaper_types::DocId;
///
/// let ids = |range: std::ops::Range<u32>| range.map(DocId::from_u32).collect::<Vec<_>>();
/// let (left, right) = (ids(0..100), ids(97..200));
///
/// let (matches, stats) = intersect_doc_ids_with_optional_skips(&left, &right, true);
/// assert_eq!(matches, ids(97..100));
/// assert!(stats.inspected_with_skips < stats.inspected_without_skips);
///
/// let (linear, _) = intersect_doc_ids_with_optional_skips(&left, &right, false);
/// assert_eq!(linear, matches);
/// ```
pub fn intersect_doc_ids_with_optional_skips(
    left: &[DocId],
    right: &[DocId],
    use_skips: bool,
) -> (Vec<DocId>, IntersectionStats) {
    if !use_skips {
        let (matches, inspected) = intersect_linear(left, right);
        return (
            matches,
            IntersectionStats {
                inspected_without_skips: inspected,
                inspected_with_skips: inspected,
            },
        );
    }

    let block = (left.len().max(right.len()) as f64).sqrt().max(2.0) as usize;
    let mut matches = Vec::new();
    let mut inspected = 0;
    let mut left_idx = 0;
    let mut right_idx = 0;

    while left_idx < left.len() && right_idx < right.len() {
        inspected += 1;
        let left_doc = left[left_idx];
        let right_doc = right[right_idx];

        if left_doc == right_doc {
            matches.push(left_doc);
            left_idx += 1;
            right_idx += 1;
        } else if left_doc < right_doc {
            left_idx = skip_forward(left, left_idx, right_doc, block);
        } else {
            right_idx = skip_forward(right, right_idx, left_doc, block);
        }
    }

    let (_, baseline) = intersect_linear(left, right);
    (
        matches,
        IntersectionStats {
            inspected_without_skips: baseline,
            inspected_with_skips: inspected,
        },
    )
}

fn skip_forward(list: &[DocId], current: usize, target: DocId, block: usize) -> usize {
    let mut next = current + 1;
    while next + block < list.len() && list[next + block] <= target {
        next += block;
    }
    next
}

fn intersect_linear(left: &[DocId], right: &[DocId]) -> (Vec<DocId>, usize) {
    let mut matches = Vec::new();
    let mut inspected = 0;
    let mut left_idx = 0;
    let mut right_idx = 0;

    while left_idx < left.len() && right_idx < right.len() {
        inspected += 1;
        match left[left_idx].cmp(&right[right_idx]) {
            std::cmp::Ordering::Equal => {
                matches.push(left[left_idx]);
                left_idx += 1;
                right_idx += 1;
            }
            std::cmp::Ordering::Less => left_idx += 1,
            std::cmp::Ordering::Greater => right_idx += 1,
        }
    }

    (matches, inspected)
}

#[cfg(test)]
mod tests {
    use repo_reaper_types::DocId;

    use super::{SkipTable, intersect_doc_ids_with_optional_skips};
    use crate::compression::{CompressedPostingList, DecodedPosting};

    #[test]
    fn skip_table_records_block_offsets_for_compressed_postings() {
        let postings = (0..8)
            .map(|doc_id| DecodedPosting {
                doc_id: DocId::from_u32(doc_id * 2),
                term_freq: 1,
                positions: Vec::new(),
            })
            .collect::<Vec<_>>();
        let compressed = CompressedPostingList::from_postings(&postings).unwrap();

        let skips = SkipTable::build(compressed.bytes(), compressed.doc_count(), 3).unwrap();

        assert_eq!(skips.pointers().len(), 2);
        assert_eq!(skips.pointers()[0].ordinal, 3);
    }

    #[test]
    fn skipped_intersection_matches_linear_intersection() {
        let left = (0..100).map(DocId::from_u32).collect::<Vec<_>>();
        let right = (50..150).map(DocId::from_u32).collect::<Vec<_>>();

        let (linear, _) = intersect_doc_ids_with_optional_skips(&left, &right, false);
        let (skipped, stats) = intersect_doc_ids_with_optional_skips(&left, &right, true);

        assert_eq!(skipped, linear);
        assert!(stats.inspected_with_skips < stats.inspected_without_skips);
    }
}
