//! Inline one hit apiece in up to three fields. The inline word already
//! contains its count. When three fields need more than eight bits per
//! offset, reuse the redundant count for their upper bits. This extends the
//! inline limit to 8,192 tokens per field. Larger rows share a
//! single allocation with runs in document-field order:
//! [key, paired positions...] or [field, last, gap count, first, gaps...].
//! Each short key stores the field, count and last possible position.
//! The first position and subsequent gaps occupy 16 bits apiece.

use std::num::NonZeroU32;

use repo_reaper_position_kernel::{
    HitWidth, PositionSlice, extend_header, extend_hit, header_parts, hit_width, narrow_counts,
    pack_run, pop_hit, prepend_extended, prepend_hit, short_header, split_count, tag_count,
};
use repo_reaper_types::DocumentField;
use serde::{Deserialize, Serialize};

mod wire;

/// One term's occurrences in one document: its counts, and its positions in each field.
///
/// A posting preserves the full machine-word counts on disk and through
/// its accessors. Positive counts normally fit alongside the field data.
///
/// [`TermBuilder`] makes postings with positions. [`unfielded`](Self::unfielded) makes one with only
/// the counts. Deserializing a fielded posting checks its field order, positions and lengths.
///
/// ```
/// use repo_reaper_postings::TermBuilder;
/// use repo_reaper_types::DocumentField;
///
/// // "error" is the second of 2 file name tokens, and tokens 4 and 40 of 60 in the content.
/// let mut builder = TermBuilder::default();
/// builder.record(DocumentField::FileName, 1);
/// builder.record(DocumentField::Content, 4);
/// builder.record(DocumentField::Content, 40);
/// let mut lengths = [0; DocumentField::ALL.len()];
/// lengths[DocumentField::FileName as usize] = 2;
/// lengths[DocumentField::Content as usize] = 60;
/// let posting = builder.finish(62, &lengths);
///
/// assert_eq!((posting.length(), posting.term_freq()), (62, 3));
/// assert_eq!(posting.field_term_freq(DocumentField::Content), 2);
/// assert_eq!(posting.field_positions(DocumentField::Content).unwrap().positions(), [4, 40]);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermDocument(Storage);

#[derive(Debug, Clone, PartialEq, Eq)]
enum Storage {
    Compact {
        length: u32,
        // The top bit marks opening content. Lower bits hold the frequency
        // for packed rows, or the inline count plus the high offset bits.
        summary: NonZeroU32,
        fields: FieldRows,
    },
    Wide(Box<Record<FieldRows>>, bool),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename = "TermDocument")]
struct Record<F> {
    length: usize,
    term_freq: usize,
    fields: F,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
enum FieldRows<P = Box<[u32]>> {
    Inline(u64),
    Packed(P),
}

#[derive(Clone, Copy)]
struct Row<'a> {
    field: DocumentField,
    length: usize,
    positions: PositionSlice<'a>,
}

enum Rows<'a> {
    Inline {
        word: u64,
        left: u8,
        width: HitWidth,
        high: u32,
    },
    Packed(&'a [u32]),
}

impl Rows<'_> {
    fn is_empty(&self) -> bool {
        matches!(self, Self::Packed([]))
    }
}

impl<'a> Iterator for Rows<'a> {
    type Item = Row<'a>;

    #[inline(always)]
    fn next(&mut self) -> Option<Row<'a>> {
        let (id, last, positions) = match *self {
            Self::Inline {
                word,
                left,
                width,
                high,
            } => {
                let (id, last, position, tail) = pop_hit(word, width);
                let (last, position, high) = extend_hit(last, position, high);
                *self = if left == 1 {
                    Self::Packed(&[])
                } else {
                    Self::Inline {
                        word: tail,
                        left: left - 1,
                        width,
                        high,
                    }
                };
                (id, last, PositionSlice::from_gaps(position, &[]))
            }
            Self::Packed([key, rest @ ..]) => {
                let header = read_header(*key, rest)?;
                let (values, rest) = header.data.split_at_checked(header.words())?;
                let positions = if header.paired {
                    PositionSlice::from_pairs(values, header.count)?
                } else {
                    let (&first, gaps) = values.split_first()?;
                    PositionSlice::from_gaps(first, gaps)
                };
                *self = Self::Packed(rest);
                (header.id, header.last, positions)
            }
            Self::Packed(_) => return None,
        };
        Some(Row {
            field: *DocumentField::ALL.get(id as usize)?,
            length: (last as usize).checked_add(1)?,
            positions,
        })
    }
}

/// `fold` lets scorers skip the positions of validated rows. Keep the
/// dispatch outside the inner loop for both formats.
struct Summaries<'a>(Rows<'a>);

impl Iterator for Summaries<'_> {
    type Item = (DocumentField, usize, usize);
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.0
            .next()
            .map(|row| (row.field, row.positions.gap_count() + 1, row.length))
    }
    #[inline(always)]
    fn fold<B, F: FnMut(B, Self::Item) -> B>(self, mut total: B, mut visit: F) -> B {
        match self.0 {
            Rows::Inline {
                mut word,
                left,
                width,
                mut high,
            } => {
                // Keep the three-visit bound visible to the optimizer,
                // including after a caller has advanced the iterator.
                for slot in 0..3 {
                    if slot == left {
                        break;
                    }
                    let (id, last, _, tail) = pop_hit(word, width);
                    let (last, _, rest) = extend_hit(last, 0, high);
                    total = visit(
                        total,
                        (DocumentField::ALL[id as usize], 1, last as usize + 1),
                    );
                    word = tail;
                    high = rest;
                }
            }
            Rows::Packed(mut data) => {
                while let [key, rest @ ..] = data {
                    let h = read_header(*key, rest).expect("validated field");
                    total = visit(
                        total,
                        (
                            DocumentField::ALL[h.id as usize],
                            h.count,
                            h.last as usize + 1,
                        ),
                    );
                    data = &h.data[h.words()..];
                }
            }
        }
        total
    }
}

struct Header<'a> {
    id: u32,
    last: u32,
    count: usize,
    paired: bool,
    data: &'a [u32],
}

impl Header<'_> {
    #[inline]
    fn words(&self) -> usize {
        if self.paired {
            self.count.div_ceil(2)
        } else {
            self.count
        }
    }
}

#[inline]
fn read_header(key: u32, rest: &[u32]) -> Option<Header<'_>> {
    if let Some((id, last, gaps)) = header_parts(key) {
        Some(Header {
            id,
            last,
            count: gaps as usize + 1,
            paired: true,
            data: rest,
        })
    } else {
        let [last, gaps, data @ ..] = rest else {
            return None;
        };
        Some(Header {
            id: key,
            last: *last,
            count: (*gaps as usize).checked_add(1)?,
            paired: false,
            data,
        })
    }
}

impl FieldRows {
    #[inline]
    fn iter(&self, high: u32) -> Rows<'_> {
        match self {
            Self::Inline(word) => {
                let left = (word >> 60) as u32;
                let width = hit_width(left).expect("validated inline count");
                Rows::Inline {
                    word: *word,
                    high,
                    left: left as u8,
                    width,
                }
            }
            Self::Packed(data) => Rows::Packed(data),
        }
    }
}

impl TermDocument {
    #[inline]
    fn new(length: usize, term_freq: usize, fields: FieldRows, early: bool) -> Self {
        if let Some((length, tf)) = narrow_counts(length, term_freq)
            && let Some(code) = tag_count(tf, early)
            && let Some(summary) = NonZeroU32::new(code)
        {
            Self(Storage::Compact {
                length,
                summary,
                fields,
            })
        } else {
            Self(Storage::Wide(
                Box::new(Record {
                    length,
                    term_freq,
                    fields,
                }),
                early,
            ))
        }
    }

    #[inline]
    fn fields(&self) -> &FieldRows {
        match &self.0 {
            Storage::Compact { fields, .. } => fields,
            Storage::Wide(row, _) => &row.fields,
        }
    }

    /// A regular inline row has at most three hits. Bias the extension
    /// by three to keep the compact tag positive and distinguish both.
    #[inline]
    fn extended(length: usize, early: bool, fields: [(u32, u32, u32); 3]) -> Option<Self> {
        let mut word = 3u64;
        let mut high = 0u32;
        for (field, last, pos) in fields.into_iter().rev() {
            (word, high) = prepend_extended(field, last, pos, word, high)?;
        }
        if high == 0 {
            return Some(Self::new(length, 3, FieldRows::Inline(word), early));
        }
        let length = u32::try_from(length).ok()?;
        let code = NonZeroU32::new(tag_count(high + 3, early)?)?;
        Some(Self(Storage::Compact {
            length,
            summary: code,
            fields: FieldRows::Inline(word),
        }))
    }

    #[inline]
    fn high(&self) -> u32 {
        match self.0 {
            Storage::Compact { summary, .. } => split_count(summary.get()).0.saturating_sub(3),
            Storage::Wide(..) => 0,
        }
    }

    /// True when this term occurs among the first 32 content tokens.
    ///
    /// Always false for an unfielded posting, which has no positions.
    ///
    /// ```
    /// # use repo_reaper_postings::TermBuilder;
    /// # use repo_reaper_types::DocumentField;
    ///
    /// let at = |position| {
    ///     let mut builder = TermBuilder::default();
    ///     builder.record(DocumentField::Content, position);
    ///     let mut lengths = [0; DocumentField::ALL.len()];
    ///     lengths[DocumentField::Content as usize] = 100;
    ///     builder.finish(100, &lengths)
    /// };
    /// assert!(at(31).in_opening_content());
    /// assert!(!at(32).in_opening_content());
    /// ```
    #[inline]
    pub fn in_opening_content(&self) -> bool {
        match &self.0 {
            Storage::Compact { summary, .. } => split_count(summary.get()).1,
            Storage::Wide(_, early) => *early,
        }
    }

    /// Returns the length in tokens of the whole document, not just of the matched fields.
    ///
    /// ```
    /// # use repo_reaper_postings::TermDocument;
    /// let posting = TermDocument::unfielded(50, 4);
    /// assert_eq!(posting.length(), 50);
    /// ```
    #[inline]
    pub fn length(&self) -> usize {
        match &self.0 {
            Storage::Compact { length, .. } => *length as usize,
            Storage::Wide(row, _) => row.length,
        }
    }
    /// Returns how often the term occurs in the document, summed over its fields.
    ///
    /// ```
    /// # use repo_reaper_postings::TermBuilder;
    /// # use repo_reaper_types::DocumentField;
    /// let mut builder = TermBuilder::default();
    /// builder.record(DocumentField::FileName, 1);
    /// builder.record(DocumentField::Content, 4);
    /// builder.record(DocumentField::Content, 40);
    /// let mut lengths = [0; DocumentField::ALL.len()];
    /// lengths[DocumentField::FileName as usize] = 2;
    /// lengths[DocumentField::Content as usize] = 60;
    /// let posting = builder.finish(62, &lengths);
    ///
    /// assert_eq!(posting.term_freq(), 3);
    /// ```
    #[inline]
    pub fn term_freq(&self) -> usize {
        match &self.0 {
            Storage::Compact {
                fields: FieldRows::Inline(word),
                ..
            } => (*word >> 60) as usize,
            Storage::Compact { summary, .. } => split_count(summary.get()).0 as usize,
            Storage::Wide(row, _) => row.term_freq,
        }
    }

    /// Makes a posting with counts but no fields or positions.
    ///
    /// `length` is the document's length in tokens. Neither count is checked against the other.
    ///
    /// ```
    /// # use repo_reaper_postings::TermDocument;
    /// let posting = TermDocument::unfielded(50, 4);
    /// assert_eq!((posting.length(), posting.term_freq()), (50, 4));
    /// assert_eq!(posting.matched_fields().count(), 0);
    /// ```
    pub fn unfielded(length: usize, term_freq: usize) -> Self {
        Self::new(length, term_freq, FieldRows::Packed(Box::default()), false)
    }

    /// Returns whether the posting records which fields the term occurs in.
    ///
    /// ```
    /// # use repo_reaper_postings::TermDocument;
    /// # use repo_reaper_postings::TermBuilder;
    /// # use repo_reaper_types::DocumentField;
    /// let mut builder = TermBuilder::default();
    /// builder.record(DocumentField::Symbol, 0);
    /// let mut lengths = [0; DocumentField::ALL.len()];
    /// lengths[DocumentField::Symbol as usize] = 3;
    /// let posting = builder.finish(3, &lengths);
    ///
    /// assert!(posting.is_fielded());
    /// assert!(!TermDocument::unfielded(3, 1).is_fielded());
    /// ```
    #[inline]
    pub fn is_fielded(&self) -> bool {
        !matches!(self.fields(),FieldRows::Packed(data) if data.is_empty())
    }

    /// Iterates over the fields that contain the term, in [`DocumentField::ALL`] order.
    ///
    /// Each item is the field, the term's frequency in it and the field's length in tokens. An
    /// unfielded posting yields nothing.
    ///
    /// ```
    /// # use repo_reaper_postings::TermBuilder;
    /// # use repo_reaper_types::DocumentField;
    /// let mut builder = TermBuilder::default();
    /// builder.record(DocumentField::FileName, 1);
    /// builder.record(DocumentField::Content, 4);
    /// builder.record(DocumentField::Content, 40);
    /// let mut lengths = [0; DocumentField::ALL.len()];
    /// lengths[DocumentField::FileName as usize] = 2;
    /// lengths[DocumentField::Content as usize] = 60;
    /// let posting = builder.finish(62, &lengths);
    ///
    /// assert_eq!(posting.matched_fields().collect::<Vec<_>>(), [
    ///     (DocumentField::FileName, 1, 2),
    ///     (DocumentField::Content, 2, 60),
    /// ]);
    /// ```
    #[inline]
    pub fn matched_fields(&self) -> impl Iterator<Item = (DocumentField, usize, usize)> + '_ {
        Summaries(self.fields().iter(self.high()))
    }

    /// Returns whether the term occurs in the file name. False for an unfielded posting.
    ///
    /// The file name precedes every other field. Inspect its ID without decoding positions.
    ///
    /// ```
    /// # use repo_reaper_postings::TermBuilder;
    /// # use repo_reaper_types::DocumentField;
    ///
    /// let found_in = |field| {
    ///     let mut builder = TermBuilder::default();
    ///     builder.record(field, 0);
    ///     builder.finish(1, &[1; DocumentField::ALL.len()])
    /// };
    /// assert!(found_in(DocumentField::FileName).in_file_name());
    /// assert!(!found_in(DocumentField::RelativePath).in_file_name());
    /// ```
    #[inline]
    pub fn in_file_name(&self) -> bool {
        match self.fields() {
            FieldRows::Inline(word) => word & 15 == DocumentField::FileName as u64,
            FieldRows::Packed(data) => data
                .first()
                .is_some_and(|key| key & 15 == DocumentField::FileName as u32),
        }
    }

    /// Returns how often the term occurs in `field`.
    ///
    /// Returns 0 for a field without the term, and for every field of an unfielded posting.
    ///
    /// ```
    /// # use repo_reaper_postings::TermBuilder;
    /// # use repo_reaper_types::DocumentField;
    /// let mut builder = TermBuilder::default();
    /// builder.record(DocumentField::FileName, 1);
    /// builder.record(DocumentField::Content, 4);
    /// builder.record(DocumentField::Content, 40);
    /// let mut lengths = [0; DocumentField::ALL.len()];
    /// lengths[DocumentField::FileName as usize] = 2;
    /// lengths[DocumentField::Content as usize] = 60;
    /// let posting = builder.finish(62, &lengths);
    ///
    /// assert_eq!(posting.field_term_freq(DocumentField::Content), 2);
    /// assert_eq!(posting.field_term_freq(DocumentField::Comment), 0);
    /// ```
    pub fn field_term_freq(&self, field: DocumentField) -> usize {
        self.field_positions(field)
            .map_or(0, |list| list.gap_count() + 1)
    }

    /// Returns the length in tokens of a matched `field`.
    ///
    /// Returns 0 for a field without the term, even if that field has tokens. Consult document
    /// metadata for unmatched fields.
    ///
    /// ```
    /// # use repo_reaper_postings::TermBuilder;
    /// # use repo_reaper_types::DocumentField;
    /// let mut builder = TermBuilder::default();
    /// builder.record(DocumentField::Content, 4);
    /// let mut lengths = [0; DocumentField::ALL.len()];
    /// lengths[DocumentField::Content as usize] = 60;
    /// lengths[DocumentField::Comment as usize] = 8;
    /// let posting = builder.finish(68, &lengths);
    ///
    /// assert_eq!(posting.field_length(DocumentField::Content), 60);
    /// assert_eq!(posting.field_length(DocumentField::Comment), 0); // 8 tokens, no match
    /// ```
    pub fn field_length(&self, field: DocumentField) -> usize {
        self.fields()
            .iter(self.high())
            .find(|p| p.field == field)
            .map_or(0, |p| p.length)
    }

    /// Returns the term's 0-based token positions in `field`, in ascending order.
    ///
    /// Returns `None` for a field without the term, and for every field of an unfielded posting.
    ///
    /// ```
    /// # use repo_reaper_postings::TermBuilder;
    /// # use repo_reaper_types::DocumentField;
    /// let mut builder = TermBuilder::default();
    /// builder.record(DocumentField::FileName, 1);
    /// builder.record(DocumentField::Content, 4);
    /// builder.record(DocumentField::Content, 40);
    /// let mut lengths = [0; DocumentField::ALL.len()];
    /// lengths[DocumentField::FileName as usize] = 2;
    /// lengths[DocumentField::Content as usize] = 60;
    /// let posting = builder.finish(62, &lengths);
    ///
    /// let positions = posting.field_positions(DocumentField::Content).unwrap();
    /// assert_eq!(positions.positions(), [4, 40]);
    /// assert!(posting.field_positions(DocumentField::Comment).is_none());
    /// ```
    #[inline]
    pub fn field_positions(&self, field: DocumentField) -> Option<PositionSlice<'_>> {
        self.fields()
            .iter(self.high())
            .find(|p| p.field == field)
            .map(|p| p.positions)
    }
}

/// Until a field repeats, each hit needs just its field and position.
/// Lengths become available only after all terms in the document are known.
enum Runs {
    Short([(u32, u32); 3]),
    Wide { words: Vec<u32>, header: usize },
}

impl Default for Runs {
    fn default() -> Self {
        Self::Short([(0, 0); 3])
    }
}

fn expand(hits: &[(u32, u32)], capacity: usize) -> Vec<u32> {
    let mut words = Vec::with_capacity(capacity.max(2 * hits.len()));
    for &(field, position) in hits {
        words.extend([field + 16, position]);
    }
    words
}

/// A full counter needs two extra words for its extent and gap count.
#[inline]
fn add_gap(words: &mut Vec<u32>, header: usize, gap: u32) {
    let key = words[header];
    if let Some(next) = extend_header(key) {
        words[header] = next;
    } else if key < 16 {
        words[header + 2] += 1;
    } else {
        widen(words, header, key % 16, 0, 4095);
    }
    words.push(gap);
}

#[cold]
fn widen(words: &mut Vec<u32>, at: usize, id: u32, last: u32, gaps: u32) {
    words[at] = id;
    words.splice(at + 1..at + 1, [last, gaps]);
}

/// Accumulates one term's positions while a document is analyzed.
///
/// Call [`record`](Self::record) for each occurrence, then [`finish`](Self::finish) once every field
/// has been read and its length is known.
///
/// ```
/// use repo_reaper_postings::TermBuilder;
/// use repo_reaper_types::DocumentField;
///
/// let mut lengths = [0; DocumentField::ALL.len()];
/// let mut builder = TermBuilder::default();
/// for (field, text) in [
///     (DocumentField::FileName, "parse rs"),
///     (DocumentField::Content, "fn parse then parse again"),
/// ] {
///     for (position, token) in text.split(' ').enumerate() {
///         lengths[field as usize] += 1;
///         if token == "parse" {
///             builder.record(field, position);
///         }
///     }
/// }
/// let posting = builder.finish(lengths.iter().sum(), &lengths);
///
/// assert_eq!((posting.length(), posting.term_freq()), (7, 3));
/// assert_eq!(posting.field_positions(DocumentField::Content).unwrap().positions(), [1, 3]);
/// ```
#[derive(Default)]
pub struct TermBuilder {
    runs: Runs,
    frequency: usize,
    field: Option<DocumentField>,
    position: u32,
    early: bool,
}

impl TermBuilder {
    /// Adds an occurrence at a 0-based token `position` in `field`.
    ///
    /// Fields arrive consecutively and positions increase within a field. Visit fields in
    /// [`DocumentField::ALL`] order. Calls that break these rules can corrupt the posting, and only
    /// some are caught by debug assertions.
    ///
    /// # Panics
    ///
    /// Panics if `position` exceeds `u32::MAX`.
    ///
    /// ```
    /// # use repo_reaper_postings::TermBuilder;
    /// # use repo_reaper_types::DocumentField;
    /// let mut builder = TermBuilder::default();
    /// builder.record(DocumentField::FileName, 1);
    /// builder.record(DocumentField::Content, 4);
    /// builder.record(DocumentField::Content, 40);
    /// let mut lengths = [0; DocumentField::ALL.len()];
    /// lengths[DocumentField::FileName as usize] = 2;
    /// lengths[DocumentField::Content as usize] = 60;
    /// let posting = builder.finish(62, &lengths);
    ///
    /// assert_eq!(posting.field_positions(DocumentField::FileName).unwrap().positions(), [1]);
    /// assert_eq!(posting.field_positions(DocumentField::Content).unwrap().positions(), [4, 40]);
    /// ```
    #[inline]
    pub fn record(&mut self, field: DocumentField, position: usize) {
        let position = u32::try_from(position).expect("field exceeds the positional index range");
        let previous = self.field.replace(field);
        self.early |=
            (field == DocumentField::Content) & repo_reaper_search_kernel::in_lead(position);
        let prev_position = std::mem::replace(&mut self.position, position);
        let count = self.frequency;
        self.frequency += 1;
        if let Runs::Short(hits) = &mut self.runs {
            if count < hits.len() && previous != Some(field) {
                hits[count] = (field as u32, position);
                return;
            }
            self.runs = Runs::Wide {
                // Room for a second field or a few deltas.
                words: expand(&hits[..count], 8),
                header: (count - 1) * 2,
            };
        }
        let Runs::Wide { words, header } = &mut self.runs else {
            unreachable!()
        };
        if previous == Some(field) {
            debug_assert!(position > prev_position);
            add_gap(words, *header, position - prev_position);
        } else {
            debug_assert!(previous < Some(field));
            *header = words.len();
            words.extend([field as u32 + 16, position]);
        }
    }

    /// Builds the posting once all field lengths are known.
    ///
    /// `length` is the document's length in tokens. `lengths` holds each field's length in tokens,
    /// indexed by `DocumentField as usize`. Every recorded position must be below its field's length,
    /// and `length` must be at least the sum of the matched fields' lengths. Neither is checked here,
    /// but deserialization rejects a posting that breaks either rule. A builder with no occurrences
    /// gives an unfielded posting with a frequency of 0.
    ///
    /// # Panics
    ///
    /// Panics if a recorded field has a length of 0 or more than 2^32 tokens.
    ///
    /// ```
    /// # use repo_reaper_postings::TermBuilder;
    /// # use repo_reaper_types::DocumentField;
    /// let mut builder = TermBuilder::default();
    /// builder.record(DocumentField::Symbol, 2);
    /// let mut lengths = [0; DocumentField::ALL.len()];
    /// lengths[DocumentField::Content as usize] = 60;
    /// lengths[DocumentField::Symbol as usize] = 5;
    /// let posting = builder.finish(65, &lengths);
    ///
    /// assert_eq!(posting.length(), 65);
    /// assert_eq!(posting.matched_fields().collect::<Vec<_>>(), [(DocumentField::Symbol, 1, 5)]);
    /// ```
    pub fn finish(
        self,
        length: usize,
        lengths: &[usize; DocumentField::ALL.len()],
    ) -> TermDocument {
        let last = |id: u32| u32::try_from(lengths[id as usize] - 1).expect("field too long");
        let term_freq = self.frequency;
        let mut words = match self.runs {
            Runs::Short(hits) => {
                let hits = &hits[..term_freq];
                if let &[(a, x), (b, y), (c, z)] = hits
                    && let Some(row) = TermDocument::extended(
                        length,
                        self.early,
                        [(a, last(a), x), (b, last(b), y), (c, last(c), z)],
                    )
                {
                    return row;
                }
                if term_freq < 3
                    && let Some(width) = hit_width(term_freq as u32)
                    && let Some(word) = hits
                        .iter()
                        .rev()
                        .try_fold(term_freq as u64, |tail, &(id, pos)| {
                            prepend_hit(width, id, last(id), pos, tail)
                        })
                {
                    return TermDocument::new(
                        length,
                        term_freq,
                        FieldRows::Inline(word),
                        self.early,
                    );
                }
                expand(hits, 0)
            }
            Runs::Wide { words, .. } => words,
        };
        let mut at = 0;
        let mut dst = 0;
        while at < words.len() {
            let key = words[at];
            let id = key % 16;
            let limit = last(id);
            if key >= 16 {
                let count = key / 16;
                if let Some(header) = short_header(id, limit, count - 1) {
                    let end = at + 1 + count as usize;
                    words[dst] = header;
                    dst += 1 + pack_run(&mut words[dst + 1..end], at - dst);
                    at = end;
                    continue;
                }
                widen(&mut words, at, id, limit, count - 1);
            }
            words[at + 1] = limit;
            let width = 4 + words[at + 2] as usize;
            if dst != at {
                words.copy_within(at..at + width, dst);
            }
            dst += width;
            at += width;
        }
        words.truncate(dst);
        TermDocument::new(
            length,
            term_freq,
            FieldRows::Packed(words.into_boxed_slice()),
            self.early,
        )
    }
}

#[cfg(test)]
mod tests {
    use repo_reaper_types::DocumentField;
    use serde_json::json;

    use super::{FieldRows, Storage, TermBuilder, TermDocument};

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn summary_fits_the_existing_posting() {
        assert_eq!(size_of::<TermDocument>(), 24);
        assert_eq!(size_of::<(u32, TermDocument)>(), 32);
    }

    #[test]
    fn counts_retain_machine_width_and_the_wire_format() {
        let edge = u32::MAX as usize;
        for length in [0, 1, edge, edge.saturating_add(1), usize::MAX] {
            for frequency in [
                0,
                1,
                (1 << 31) - 1,
                1 << 31,
                edge,
                edge.saturating_add(1),
                usize::MAX,
            ] {
                let row = TermDocument::unfielded(length, frequency);
                assert_eq!((row.length(), row.term_freq()), (length, frequency));
                assert_eq!(
                    matches!(row.0, Storage::Compact { .. }),
                    length <= edge && (1..1 << 31).contains(&frequency)
                );
                let wire = json!({"length":length, "term_freq":frequency,"fields":{"Packed":[]}});
                assert_eq!(serde_json::to_value(&row).unwrap(), wire);
                assert_eq!(serde_json::from_value::<TermDocument>(wire).unwrap(), row);
            }
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn large_document_counts_preserve_packed_positions() {
        let mut builder = TermBuilder::default();
        let mut lengths = [0; DocumentField::ALL.len()];
        let length = u32::MAX as usize + 1;
        lengths[DocumentField::Content as usize] = length;
        builder.record(DocumentField::Content, length - 1);
        let row = builder.finish(length, &lengths);
        assert_eq!(row.length(), length);
        assert_eq!(row.term_freq(), 1);
        assert_eq!(
            row.field_positions(DocumentField::Content).unwrap().first(),
            u32::MAX
        );
        assert_eq!(
            serde_json::from_slice::<TermDocument>(&serde_json::to_vec(&row).unwrap()).unwrap(),
            row
        );
    }

    fn check_summary(row: &TermDocument) {
        assert_eq!(
            row.in_opening_content(),
            row.field_positions(DocumentField::Content)
                .is_some_and(|p| p.first() < 32)
        );
        let expected = row
            .fields()
            .iter(row.high())
            .map(|item| (item.field, item.positions.positions().len(), item.length))
            .collect::<Vec<_>>();
        for consumed in 0..=expected.len() {
            let mut iter = row.matched_fields();
            for &entry in &expected[..consumed] {
                assert_eq!(iter.next(), Some(entry));
            }
            let rest = iter.fold(Vec::new(), |mut items, entry| {
                items.push(entry);
                items
            });
            assert_eq!(rest, expected[consumed..]);
        }
    }

    #[test]
    fn count_and_length_spills_preserve_following_headers() {
        let mut builder = TermBuilder::default();
        let mut lengths = [0; DocumentField::ALL.len()];
        let runs = [
            (3, 1 << 16),
            (4095, 4095),
            (4096, 4096),
            (2, (1 << 16) + 1),
            (4100, (1 << 16) + 1),
            (1, 1),
        ];
        for (i, (count, length)) in runs.into_iter().enumerate() {
            lengths[i] = length;
            for pos in length - count..length {
                builder.record(DocumentField::ALL[i], pos);
            }
        }
        let row = builder.finish(lengths.iter().sum(), &lengths);
        let FieldRows::Packed(words) = row.fields() else {
            panic!("wide row")
        };
        // Three compact runs with odd counts and three full-width runs.
        assert_eq!(words.len(), 3 + 2 + 2048 + 1 + 3 * 3 + 4096 + 2 + 4100);
        let bytes = serde_json::to_vec(&row).unwrap();
        let decoded: TermDocument = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(row, decoded);
        check_summary(&decoded);
        for (i, (count, length)) in runs.into_iter().enumerate() {
            let field = DocumentField::ALL[i];
            assert_eq!(row.field_term_freq(field), count);
            assert_eq!(row.field_length(field), length);
            let actual = row.field_positions(field).unwrap().positions();
            assert!(
                actual
                    .into_iter()
                    .eq((length - count) as u32..length as u32)
            );
        }
    }

    #[test]
    fn singleton_and_wide_fields_round_trip() {
        for (len, inline) in [(1, true), (1 << 28, true), ((1 << 28) + 1, false)] {
            let mut builder = TermBuilder::default();
            let field = DocumentField::Frontmatter;
            builder.record(field, len - 1);
            let row = builder.finish(len, &[len; DocumentField::ALL.len()]);
            assert_eq!(matches!(row.fields(), FieldRows::Inline(_)), inline);
            assert_eq!(
                row.field_positions(field).unwrap().positions(),
                [(len - 1) as u32]
            );
            assert_eq!(row.field_length(field), len);
            let json = serde_json::to_vec(&row).unwrap();
            assert_eq!(serde_json::from_slice::<TermDocument>(&json).unwrap(), row);
        }
    }

    #[test]
    fn extended_positions_retain_high_bits_and_the_packed_wire_format() {
        use DocumentField::{Content, Identifier, Symbol};
        // Cases include position low bytes larger than the extent's low byte.
        for last in [255, 256, 257, 4095, 8191, 8192] {
            for first in [0, 31, 32, 255, last] {
                let mut builder = TermBuilder::default();
                let mut lengths = [0; DocumentField::ALL.len()];
                let hits = [
                    (Content, last, first),
                    (Identifier, 1024, 1023),
                    (Symbol, 511, 257),
                ];
                let mut words = Vec::new();
                for (field, end, pos) in hits {
                    lengths[field as usize] = end + 1;
                    builder.record(field, pos);
                    words.extend([
                        super::short_header(field as u32, end as u32, 0).unwrap(),
                        pos as u32,
                    ]);
                }
                let length = lengths.iter().sum();
                let row = builder.finish(length, &lengths);
                assert_eq!(matches!(row.fields(), FieldRows::Inline(_)), last < 8192);
                assert_eq!(row.in_opening_content(), first < 32);
                assert_eq!(row.term_freq(), 3);
                for (field, end, pos) in hits {
                    assert_eq!(row.field_length(field), end + 1);
                    assert_eq!(
                        row.field_positions(field).unwrap().positions(),
                        [pos as u32]
                    );
                }
                check_summary(&row);
                let old = json!({"length": length, "term_freq": 3, "fields": {"Packed": words}});
                assert_eq!(serde_json::to_value(&row).unwrap(), old);
                assert_eq!(serde_json::from_value::<TermDocument>(old).unwrap(), row);
            }
        }
    }

    #[test]
    fn short_runs_round_trip_at_every_width_and_field_combination() {
        for mask in 1u32..1 << DocumentField::ALL.len() {
            let limit = match mask.count_ones() {
                1 => 1 << 28,
                2 | 3 => 1 << 13,
                _ => continue,
            };
            for length in [1, limit, limit + 1] {
                let fields = DocumentField::ALL
                    .into_iter()
                    .filter(|&field| mask & (1 << field as usize) != 0);
                let mut builder = TermBuilder::default();
                for field in fields.clone() {
                    builder.record(field, length - 1);
                }
                let row = builder.finish(
                    length * mask.count_ones() as usize,
                    &[length; DocumentField::ALL.len()],
                );
                assert_eq!(
                    matches!(row.fields(), FieldRows::Inline(_)),
                    length <= limit
                );
                assert_eq!(row.in_file_name(), mask & 1 != 0);
                let decoded: TermDocument =
                    serde_json::from_slice(&serde_json::to_vec(&row).unwrap()).unwrap();
                assert_eq!(decoded, row);
                check_summary(&decoded);
                assert!(
                    decoded
                        .matched_fields()
                        .eq(fields.clone().map(|f| (f, 1, length)))
                );
                for field in fields {
                    assert_eq!(
                        decoded.field_positions(field).unwrap().positions(),
                        [(length - 1) as u32]
                    );
                }
            }
        }
    }

    #[test]
    fn repeated_field_after_two_distinct_hits_keeps_the_prefix() {
        let mut builder = TermBuilder::default();
        let [first, second, third, ..] = DocumentField::ALL;
        for (field, pos) in [(first, 1), (second, 2), (third, 3), (third, 6)] {
            builder.record(field, pos);
        }
        let doc = builder.finish(21, &[7; DocumentField::ALL.len()]);
        assert_eq!(
            doc.matched_fields().collect::<Vec<_>>(),
            [(first, 1, 7), (second, 1, 7), (third, 2, 7)]
        );
        assert_eq!(doc.field_positions(third).unwrap().positions(), [3, 6]);
    }

    #[test]
    fn rejects_truncated_unordered_and_out_of_range_fields() {
        let reject = |length, term_freq, fields| {
            let encoded = json!({"length":length,"term_freq":term_freq,"fields":fields});
            assert!(
                serde_json::from_value::<TermDocument>(encoded.clone()).is_err(),
                "{encoded}"
            );
        };
        let packed = |words: &[u32]| json!({"Packed":words});
        for count in [0u64, 4, 15] {
            reject(10, 1, json!({"Inline":count<<60}));
        }
        let pair = 2u64 << 60;
        reject(2, 2, json!({"Inline":pair})); // same field twice
        reject(2, 2, json!({"Inline":pair | 1})); // fields out of order
        reject(2, 2, json!({"Inline":pair | (15u64<<30)}));
        reject(1, 2, json!({"Inline":pair | (1u64<<30)}));
        reject(3, 2, json!({"Inline":pair | (1u64<<30) | (1u64<<47)}));
        reject(10_u64, 1, json!({"Inline": (1u64<<60) | 15}));
        reject(10, 1, json!({"Inline": (1u64<<60) | (1u64<<32)}));
        reject(10, 2, json!({"Inline": 1u64<<60}));
        reject(10, 1, packed(&[0, 0, 0]));
        reject(10, 1, packed(&[65536, 0, 0, 0]));
        reject(10, 1, packed(&[16]));
        reject(10, 1, packed(&[16, 1]));
        reject(10, 2, packed(&[32, 0]));
        reject(10, 2, packed(&[16, 0, 16, 0]));
        reject(10, 2, packed(&[32 + 65536, 0, 0]));
        reject(10, 2, packed(&[32 + 65536, 0, 2]));
        reject(10, 1, packed(&[0, 1, u32::MAX, 0]));
        reject(10, 2, packed(&[2, 1, 1, 1, 0]));
        reject(10, 2, packed(&[2, 1, 1, 0, 2]));
        reject(10, 2, packed(&[3, 0, 0, 0, 3, 0, 0, 0]));
        reject(10, 2, packed(&[3, 0, 0, 0, 2, 0, 0, 0]));
        reject(9, 2, packed(&[0, 4, 0, 0, 1, 4, 0, 0]));
        reject(1_u64 << 32, 2, packed(&[0, u32::MAX, 1, u32::MAX, 1]));
    }

    quickcheck::quickcheck! {
        fn matches_uncompressed_lists(data:Vec<Vec<bool>>) -> bool {
            let mut builder=TermBuilder::default();
            let mut lengths=[0;DocumentField::ALL.len()];
            let mut expected=Vec::new();
            for (i,bits) in data.iter().take(lengths.len()).enumerate() {
                lengths[i]=bits.len();
                let field=DocumentField::ALL[i];
                let positions:Vec<_>=bits.iter().enumerate().filter(|&(_,hit)|*hit).map(|(position,_)|position as u32).collect();
                for &pos in &positions {
                    builder.record(field,pos as usize);
                }
                if !positions.is_empty() {
                    expected.push((field,bits.len(),positions));
                }
            }
            let row=builder.finish(lengths.iter().sum(),&lengths);
            let bytes=serde_json::to_vec(&row).unwrap();
            let decoded:TermDocument=serde_json::from_slice(&bytes).unwrap();
            check_summary(&decoded);
            let actual=decoded.matched_fields().map(|(field,tf,length)|{
                let pos=decoded.field_positions(field).unwrap().positions();
                assert_eq!(tf,pos.len());
                (field,length,pos)
            }).collect::<Vec<_>>();
            decoded==row && actual==expected
                && decoded.in_file_name()==actual.iter().any(|(f,_,_)| *f==DocumentField::FileName)
        }
    }

    #[test]
    fn sparse_fields_preserve_every_count_and_gap() {
        for mask in 1..1 << DocumentField::ALL.len() {
            let mut builder = TermBuilder::default();
            let mut length = 0;
            for (i, field) in DocumentField::ALL.into_iter().enumerate() {
                if mask & (1 << i) != 0 {
                    for position in [0, i + 1, i + 3] {
                        builder.record(field, position);
                    }
                    length += i + 4;
                }
            }
            let posting = builder.finish(length, &std::array::from_fn(|i| i + 4));
            assert_eq!(posting.length(), length);
            assert_eq!(posting.in_file_name(), mask & 1 != 0);
            assert_eq!(posting.term_freq(), (mask as u32).count_ones() as usize * 3);
            for (i, field) in DocumentField::ALL.into_iter().enumerate() {
                if mask & (1 << i) != 0 {
                    assert_eq!(posting.field_term_freq(field), 3);
                    assert_eq!(posting.field_length(field), i + 4);
                    assert_eq!(
                        posting.field_positions(field).unwrap().positions(),
                        [0, i as u32 + 1, i as u32 + 3]
                    );
                } else {
                    assert_eq!(posting.field_term_freq(field), 0);
                    assert!(posting.field_positions(field).is_none());
                }
            }
        }
    }
}
