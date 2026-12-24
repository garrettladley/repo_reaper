//! Each posting stores only the fields that contain the term.

use repo_reaper_search_kernel::PositionList;
use repo_reaper_types::DocumentField;

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TermDocument {
    pub length: usize,
    pub term_freq: usize,
    fields: Box<[FieldPosting]>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct FieldPosting {
    field: DocumentField,
    length: usize,
    positions: PositionList,
}

impl TermDocument {
    pub fn unfielded(length: usize, term_freq: usize) -> Self {
        Self {
            length,
            term_freq,
            fields: Box::default(),
        }
    }

    pub fn is_fielded(&self) -> bool {
        !self.fields.is_empty()
    }

    pub fn matched_fields(&self) -> impl Iterator<Item = (DocumentField, usize, usize)> + '_ {
        self.fields
            .iter()
            .map(|entry| (entry.field, entry.positions.gaps().len() + 1, entry.length))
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

    pub fn field_positions(&self, field: DocumentField) -> Option<&PositionList> {
        self.fields
            .iter()
            .find(|p| p.field == field)
            .map(|p| &p.positions)
    }
}

#[derive(Default)]
pub(crate) struct TermBuilder {
    frequency: usize,
    fields: Vec<FieldPosting>,
}

impl TermBuilder {
    /// Fields arrive consecutively and positions increase within a field.
    pub fn record(&mut self, field: DocumentField, position: usize) {
        let position = u32::try_from(position).expect("field exceeds the positional index range");
        self.frequency += 1;
        if let Some(previous) = self.fields.last_mut()
            && previous.field == field
        {
            assert!(previous.positions.push(position));
            return;
        }
        if self.fields.is_empty() {
            self.fields.reserve_exact(1);
        }
        self.fields.push(FieldPosting {
            field,
            length: 0,
            positions: PositionList::single(position),
        });
    }

    pub fn finish(
        mut self,
        length: usize,
        lengths: &[usize; DocumentField::ALL.len()],
    ) -> TermDocument {
        for entry in &mut self.fields {
            entry.length = lengths[entry.field as usize];
        }
        TermDocument {
            length,
            term_freq: self.frequency,
            fields: self.fields.into_boxed_slice(),
        }
    }
}

#[cfg(test)]
mod tests {
    use repo_reaper_types::DocumentField;

    use super::TermBuilder;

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
