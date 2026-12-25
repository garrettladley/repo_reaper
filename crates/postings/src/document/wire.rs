//! JSON retains explicit counts. Binary postings only need an independent
//! frequency for unfielded data. Validation counts the field occurrences.

use repo_reaper_position_kernel::{
    count_first, count_last, hit_width, transpose_pair, valid_slice,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};

use super::{FieldRows, Record, TermDocument};

#[derive(Serialize, Deserialize)]
enum Binary<P> {
    Inline(usize, u64),
    Packed(usize, P),
    Plain(usize, usize),
}

struct Pairs<'a>(&'a [u32]);

impl Serialize for Pairs<'_> {
    fn serialize<S: Serializer>(&self, writer: S) -> Result<S::Ok, S::Error> {
        writer.collect_seq(self.0.iter().copied().map(transpose_pair))
    }
}

impl Serialize for TermDocument {
    fn serialize<S: Serializer>(&self, writer: S) -> Result<S::Ok, S::Error> {
        let length = self.length();
        // Expand extended hits on the stack to six packed words. The extended
        // form exists only in memory, not in the binary or JSON format.
        let mut words = [0; 6];
        let fields = match self.fields() {
            FieldRows::Inline(word) if self.high() == 0 => FieldRows::Inline(*word),
            fields @ FieldRows::Inline(_) => {
                for (slot, hit) in words
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(fields.iter(self.high()))
                {
                    slot[0] = super::short_header(hit.field as u32, (hit.length - 1) as u32, 0)
                        .expect("13-bit inline length");
                    slot[1] = hit.positions.first();
                }
                FieldRows::Packed(&words[..])
            }
            FieldRows::Packed(data) => FieldRows::Packed(&data[..]),
        };
        if writer.is_human_readable() {
            return Record {
                length,
                term_freq: self.term_freq(),
                fields,
            }
            .serialize(writer);
        }
        let data = match fields {
            FieldRows::Inline(word) => Binary::Inline(length, count_first(word)),
            FieldRows::Packed([]) => Binary::Plain(length, self.term_freq()),
            FieldRows::Packed(rows) => Binary::Packed(length, Pairs(rows)),
        };
        data.serialize(writer)
    }
}

impl<'de> Deserialize<'de> for TermDocument {
    fn deserialize<D: Deserializer<'de>>(reader: D) -> Result<Self, D::Error> {
        let (length, fields, expected) = if reader.is_human_readable() {
            let row = Record::<FieldRows>::deserialize(reader)?;
            if matches!(&row.fields,FieldRows::Packed(words) if words.is_empty()) {
                return Ok(Self::unfielded(row.length, row.term_freq));
            }
            (row.length, row.fields, Some(row.term_freq))
        } else {
            match Binary::<Box<[u32]>>::deserialize(reader)? {
                Binary::Plain(length, count) => return Ok(Self::unfielded(length, count)),
                Binary::Inline(length, word) => (length, FieldRows::Inline(count_last(word)), None),
                Binary::Packed(length, mut words) => {
                    for word in &mut words {
                        *word = transpose_pair(*word);
                    }
                    (length, FieldRows::Packed(words), None)
                }
            }
        };
        let (count, early) = fields
            .checked_frequency(length)
            .ok_or_else(|| D::Error::custom("invalid field posting"))?;
        if expected.is_some_and(|n| n != count) {
            return Err(D::Error::custom("inconsistent posting frequency"));
        }
        if count == 3
            && let FieldRows::Packed(words) = &fields
            && let [a, x, b, y, c, z] = words[..]
        {
            let hit = |key, position| {
                let (id, last, gaps) = super::header_parts(key)?;
                (gaps == 0).then_some((id, last, position))
            };
            if let (Some(i), Some(j), Some(k)) = (hit(a, x), hit(b, y), hit(c, z))
                && let Some(row) = Self::extended(length, early, [i, j, k])
                && row.high() != 0
            {
                return Ok(row);
            }
        }
        Ok(Self::new(length, count, fields, early))
    }
}

impl FieldRows {
    fn checked_frequency(&self, length: usize) -> Option<(usize, bool)> {
        if let Self::Inline(word) = self {
            hit_width((word >> 60) as u32)?;
        }
        let mut rows = self.iter(0);
        let mut early = false;
        let mut previous = None;
        let mut total = 0usize;
        let mut budget = length;
        while !rows.is_empty() {
            let row = rows.next()?;
            if previous.is_some_and(|field| field >= row.field)
                || !valid_slice(row.positions, (row.length - 1) as u32)
            {
                return None;
            }
            if row.field == repo_reaper_types::DocumentField::Content {
                early = repo_reaper_search_kernel::in_lead(row.positions.first());
            }
            budget = budget.checked_sub(row.length)?;
            total = total.checked_add(row.positions.gap_count() + 1)?;
            previous = Some(row.field);
        }
        (total > 0).then_some((total, early))
    }
}
