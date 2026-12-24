//! A term's fields share a single allocation. Inline the common case of one
//! occurrence in one field. Longer rows store runs in document-field order:
//! [field, last possible position, gap count, first position, gaps...].

use repo_reaper_search_kernel::{PositionSlice, field_words, inline_field, valid_positions};
use repo_reaper_types::DocumentField;
use serde::{Deserialize, Serialize, de::Error};

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TermDocument {
    pub length: usize,
    pub term_freq: usize,
    fields: FieldRows,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
enum FieldRows {
    Single { key: u32, position: u32 },
    Packed(Box<[u32]>),
}

#[derive(Clone, Copy)]
struct Row<'a> {
    field: DocumentField,
    length: usize,
    positions: PositionSlice<'a>,
}

enum Rows<'a> {
    Single(u32, u32),
    Packed(&'a [u32]),
}

impl Rows<'_> {
    fn is_empty(&self) -> bool {
        matches!(self, Self::Packed([]))
    }
}

impl<'a> Iterator for Rows<'a> {
    type Item = Row<'a>;

    #[inline]
    fn next(&mut self) -> Option<Row<'a>> {
        let (id, last, positions) = match *self {
            Self::Single(key, position) => {
                *self = Self::Packed(&[]);
                (key % 16, key / 16, PositionSlice::from_gaps(position, &[]))
            }
            Self::Packed([id, last, count, first, tail @ ..]) => {
                let gaps = *count as usize;
                let (run, rest) = tail.split_at_checked(gaps)?;
                *self = Self::Packed(rest);
                (*id, *last, PositionSlice::from_gaps(*first, run))
            }
            Self::Packed(_) => return None,
        };
        Some(Row {
            field: *DocumentField::ALL.get(id as usize)?,
            length: (last as usize).checked_add(1)?,
            positions,
        })
    }

    // Keep the inline/packed dispatch outside the loop for aggregations.
    #[inline]
    fn fold<B, F: FnMut(B, Row<'a>) -> B>(mut self, mut acc: B, mut f: F) -> B {
        if matches!(self, Self::Single(..)) {
            if let Some(row) = self.next() {
                acc = f(acc, row);
            }
        } else {
            for row in self {
                acc = f(acc, row);
            }
        }
        acc
    }
}

impl FieldRows {
    #[inline]
    fn iter(&self) -> Rows<'_> {
        match self {
            Self::Single { key, position } => Rows::Single(*key, *position),
            Self::Packed(data) => Rows::Packed(data),
        }
    }
}

impl<'de> Deserialize<'de> for TermDocument {
    fn deserialize<D: serde::Deserializer<'de>>(reader: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Encoded {
            length: usize,
            term_freq: usize,
            fields: FieldRows,
        }
        let Encoded {
            length,
            term_freq,
            fields,
        } = Encoded::deserialize(reader)?;
        let doc = Self {
            length,
            term_freq,
            fields,
        };
        let mut rows = doc.fields.iter();
        if !rows.is_empty() {
            let mut previous = None;
            let mut remaining = term_freq;
            let mut budget = length;
            while !rows.is_empty() {
                let row = rows
                    .next()
                    .ok_or_else(|| D::Error::custom("invalid packed field"))?;
                let first = row.positions.first();
                let gaps = row.positions.gaps();
                if previous.is_some_and(|field| field >= row.field)
                    || row.length > budget
                    || gaps.len() >= remaining
                    || !valid_positions(first, gaps, (row.length - 1) as u32)
                {
                    return Err(D::Error::custom("inconsistent field posting"));
                }
                budget -= row.length;
                remaining -= gaps.len() + 1;
                previous = Some(row.field);
            }
            if remaining != 0 {
                return Err(D::Error::custom("inconsistent posting frequency"));
            }
        }
        Ok(doc)
    }
}

impl TermDocument {
    pub fn unfielded(length: usize, term_freq: usize) -> Self {
        Self {
            length,
            term_freq,
            fields: FieldRows::Packed(Box::default()),
        }
    }

    #[inline]
    pub fn is_fielded(&self) -> bool {
        !self.fields.iter().is_empty()
    }

    #[inline]
    pub fn matched_fields(&self) -> impl Iterator<Item = (DocumentField, usize, usize)> + '_ {
        self.fields
            .iter()
            .map(|entry| (entry.field, entry.positions.gaps().len() + 1, entry.length))
    }

    /// The file name precedes every other field. Inspect the tag without decoding positions.
    #[inline]
    pub fn in_file_name(&self) -> bool {
        match &self.fields {
            FieldRows::Single { key, .. } => *key % 16 == DocumentField::FileName as u32,
            FieldRows::Packed(data) => data.first() == Some(&(DocumentField::FileName as u32)),
        }
    }

    pub fn field_term_freq(&self, field: DocumentField) -> usize {
        self.field_positions(field)
            .map_or(0, |list| list.gaps().len() + 1)
    }

    /// Length in a matched field. Consult document metadata for unmatched fields.
    pub fn field_length(&self, field: DocumentField) -> usize {
        self.fields
            .iter()
            .find(|p| p.field == field)
            .map_or(0, |p| p.length)
    }

    #[inline]
    pub fn field_positions(&self, field: DocumentField) -> Option<PositionSlice<'_>> {
        self.fields
            .iter()
            .find(|p| p.field == field)
            .map(|p| p.positions)
    }
}

#[derive(Default)]
pub(crate) struct TermBuilder {
    words: Vec<u32>,
    frequency: usize,
    header: usize,
    field: Option<DocumentField>,
    position: u32,
}

impl TermBuilder {
    /// Fields arrive consecutively and positions increase within a field.
    #[inline]
    pub fn record(&mut self, field: DocumentField, position: usize) {
        let position = u32::try_from(position).expect("field exceeds the positional index range");
        if let Some(previous) = self.field {
            if self.words.is_empty() {
                self.words.reserve_exact(8);
                self.words.extend([previous as u32, 0, 0, self.position]);
            }
            if previous == field {
                debug_assert!(position > self.position);
                self.words[self.header + 2] += 1;
                self.words.push(position - self.position);
            } else {
                debug_assert!(previous < field);
                self.header = self.words.len();
                self.words.extend([field as u32, 0, 0, position]);
            }
        }
        self.position = position;
        self.field = Some(field);
        self.frequency += 1;
    }

    pub fn finish(
        mut self,
        length: usize,
        lengths: &[usize; DocumentField::ALL.len()],
    ) -> TermDocument {
        let last = |id: u32| u32::try_from(lengths[id as usize] - 1).expect("field too long");
        if self.frequency == 1 {
            let id = self.field.expect("one field") as u32;
            let bound = last(id);
            if let Some(key) = inline_field(id, bound) {
                return TermDocument {
                    length,
                    term_freq: 1,
                    fields: FieldRows::Single {
                        key,
                        position: self.position,
                    },
                };
            }
            self.words.extend([id, bound, 0, self.position]);
        } else {
            let mut words = self.words.as_mut_slice();
            while !words.is_empty() {
                words[1] = last(words[0]);
                let n = field_words(words.len(), words[2]).expect("complete field");
                words = &mut words[n..];
            }
        }
        TermDocument {
            length,
            term_freq: self.frequency,
            fields: FieldRows::Packed(self.words.into_boxed_slice()),
        }
    }
}

#[cfg(test)]
mod tests {
    use repo_reaper_types::DocumentField;
    use serde_json::json;

    use super::{FieldRows, TermBuilder, TermDocument};

    #[test]
    fn singleton_and_wide_fields_round_trip() {
        for (len, inline) in [(1, true), (1 << 28, true), ((1 << 28) + 1, false)] {
            let mut builder = TermBuilder::default();
            let field = DocumentField::Frontmatter;
            builder.record(field, len - 1);
            let row = builder.finish(len, &[len; DocumentField::ALL.len()]);
            assert_eq!(matches!(row.fields, FieldRows::Single { .. }), inline);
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
    fn rejects_truncated_unordered_and_out_of_range_fields() {
        let reject = |length, term_freq, fields| {
            let encoded = json!({"length":length,"term_freq":term_freq,"fields":fields});
            assert!(
                serde_json::from_value::<TermDocument>(encoded.clone()).is_err(),
                "{encoded}"
            );
        };
        let packed = |words: &[u32]| json!({"Packed":words});
        reject(10_u64, 1, json!({"Single":{"key":15,"position":0}}));
        reject(10, 1, json!({"Single":{"key":0,"position":1}}));
        reject(10, 2, json!({"Single":{"key":0,"position":0}}));
        reject(10, 1, packed(&[0, 0, 0]));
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
            assert_eq!(posting.length, length);
            assert_eq!(posting.in_file_name(), mask & 1 != 0);
            assert_eq!(posting.term_freq, (mask as u32).count_ones() as usize * 3);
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
