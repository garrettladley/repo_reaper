//! Lengths are keyed by a fixed, dense set of document fields.

use std::{collections::HashMap, fmt};

use repo_reaper_position_kernel::{decode_length, encode_length};
use repo_reaper_types::DocumentField;
use serde::{
    Deserialize, Deserializer, Serialize, Serializer,
    de::{MapAccess, Visitor},
    ser::SerializeMap,
};

const FIELDS: usize = DocumentField::ALL.len();

#[derive(Debug, Clone)]
enum Storage {
    Inline([u16; FIELDS]),
    Wide(Box<[Option<usize>; FIELDS]>),
}

/// A small map that keeps a zero length distinct from an absent field.
/// Serialized as the same map of field names to machine-sized counts.
///
/// Lengths are token counts. Lengths up to 65,534 are stored inline; a larger one moves the map to
/// the heap. Equality compares the entries and ignores which storage is in use.
///
/// Build one from an iterator of pairs or from a `HashMap`. If a field repeats, the last wins.
///
/// ```
/// use repo_reaper_documents::FieldLengths;
/// use repo_reaper_types::DocumentField;
///
/// let lengths: FieldLengths =
///     [(DocumentField::Content, 40), (DocumentField::Comment, 0)].into_iter().collect();
/// assert_eq!(lengths.get(DocumentField::Content), Some(40));
/// assert_eq!(lengths.get(DocumentField::Comment), Some(0));
/// assert_eq!(lengths.get(DocumentField::Symbol), None);
/// ```
#[derive(Debug, Clone)]
pub struct FieldLengths(Storage);

impl Default for FieldLengths {
    fn default() -> Self {
        Self(Storage::Inline([0; FIELDS]))
    }
}

impl FieldLengths {
    /// Returns the recorded length, or `None` if `field` was never inserted.
    ///
    /// ```
    /// use repo_reaper_documents::FieldLengths;
    /// use repo_reaper_types::DocumentField;
    ///
    /// let mut lengths = FieldLengths::default();
    /// lengths.insert(DocumentField::Import, 0);
    /// assert_eq!(lengths.get(DocumentField::Import), Some(0));
    /// assert_eq!(lengths.get(DocumentField::Symbol), None);
    /// ```
    #[inline]
    pub fn get(&self, field: DocumentField) -> Option<usize> {
        let i = field as usize;
        match &self.0 {
            Storage::Inline(counts) => decode_length(counts[i]),
            Storage::Wide(counts) => counts[i],
        }
    }

    /// Sets the length of `field` and returns the previous one, or `None` if it was absent.
    ///
    /// ```
    /// use repo_reaper_documents::FieldLengths;
    /// use repo_reaper_types::DocumentField;
    ///
    /// let mut lengths = FieldLengths::default();
    /// assert_eq!(lengths.insert(DocumentField::Content, 12), None);
    /// assert_eq!(lengths.insert(DocumentField::Content, 100_000), Some(12));
    /// assert_eq!(lengths.get(DocumentField::Content), Some(100_000));
    /// ```
    pub fn insert(&mut self, field: DocumentField, length: usize) -> Option<usize> {
        let i = field as usize;
        match &mut self.0 {
            Storage::Inline(counts) => {
                if let Some(code) = encode_length(length) {
                    return decode_length(std::mem::replace(&mut counts[i], code));
                }
                let mut wide = Box::new(counts.map(decode_length));
                let old = wide[i].replace(length);
                self.0 = Storage::Wide(wide);
                old
            }
            Storage::Wide(counts) => counts[i].replace(length),
        }
    }

    /// Yields the recorded fields in [`DocumentField::ALL`] order, whatever the insertion order.
    ///
    /// ```
    /// use repo_reaper_documents::FieldLengths;
    /// use repo_reaper_types::DocumentField;
    ///
    /// let mut lengths = FieldLengths::default();
    /// lengths.insert(DocumentField::Comment, 2);
    /// lengths.insert(DocumentField::Content, 9);
    /// assert!(lengths.iter().eq([(DocumentField::Content, 9), (DocumentField::Comment, 2)]));
    /// ```
    pub fn iter(&self) -> impl Iterator<Item = (DocumentField, usize)> {
        DocumentField::ALL
            .into_iter()
            .filter_map(|field| self.get(field).map(|length| (field, length)))
    }

    /// Counts the recorded fields, including those of length 0. This is not a token total.
    ///
    /// ```
    /// use repo_reaper_documents::FieldLengths;
    /// use repo_reaper_types::DocumentField;
    ///
    /// let mut lengths = FieldLengths::default();
    /// lengths.insert(DocumentField::Content, 9);
    /// lengths.insert(DocumentField::Comment, 0);
    /// assert_eq!(lengths.len(), 2);
    /// ```
    pub fn len(&self) -> usize {
        self.iter().count()
    }

    /// Returns `true` when no field is recorded. A recorded length of 0 makes this `false`.
    ///
    /// ```
    /// use repo_reaper_documents::FieldLengths;
    /// use repo_reaper_types::DocumentField;
    ///
    /// let mut lengths = FieldLengths::default();
    /// assert!(lengths.is_empty());
    /// lengths.insert(DocumentField::Content, 0);
    /// assert!(!lengths.is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.iter().next().is_none()
    }
}

impl PartialEq for FieldLengths {
    fn eq(&self, other: &Self) -> bool {
        self.iter().eq(other.iter())
    }
}

impl Eq for FieldLengths {}

impl FromIterator<(DocumentField, usize)> for FieldLengths {
    fn from_iter<I: IntoIterator<Item = (DocumentField, usize)>>(entries: I) -> Self {
        let mut result = Self::default();
        for (key, value) in entries {
            result.insert(key, value);
        }
        result
    }
}

impl From<HashMap<DocumentField, usize>> for FieldLengths {
    fn from(map: HashMap<DocumentField, usize>) -> Self {
        map.into_iter().collect()
    }
}

impl Serialize for FieldLengths {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.len()))?;
        for (field, count) in self.iter() {
            map.serialize_entry(&field, &count)?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for FieldLengths {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Lengths;
        impl<'de> Visitor<'de> for Lengths {
            type Value = FieldLengths;
            fn expecting(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
                out.write_str("a map of document fields to lengths")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut lengths = FieldLengths::default();
                while let Some((field, length)) = map.next_entry()? {
                    lengths.insert(field, length);
                }
                Ok(lengths)
            }
        }
        deserializer.deserialize_map(Lengths)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widening_preserves_omissions_zeros_and_logical_equality() {
        let mut counts = FieldLengths::default();
        assert!(counts.is_empty());
        assert_eq!(counts.insert(DocumentField::Content, 0), None);
        counts.insert(DocumentField::Import, 65534);
        assert!(matches!(counts.0, Storage::Inline(_)));
        let original = counts.clone();
        assert_eq!(counts.insert(DocumentField::Content, 65535), Some(0));
        assert!(matches!(counts.0, Storage::Wide(_)));
        assert_eq!(counts.get(DocumentField::Import), Some(65534));
        assert_eq!(counts.get(DocumentField::Symbol), None);
        assert_eq!(counts.insert(DocumentField::Content, 0), Some(65535));
        assert_eq!(counts, original);
        assert_eq!(counts.len(), 2);
        for (i, field) in DocumentField::ALL.into_iter().enumerate() {
            assert_eq!(field as usize, i);
            counts.insert(field, usize::MAX - i);
        }
        for (i, (field, value)) in counts.iter().enumerate() {
            assert_eq!(field, DocumentField::ALL[i]);
            assert_eq!(value, usize::MAX - i);
        }
    }

    quickcheck::quickcheck! {
        fn changes_match_map_and_json(steps: Vec<(u8, usize)>) -> bool {
            let mut lengths = FieldLengths::default();
            let mut oracle = HashMap::new();
            for (key, raw) in steps {
                let field = DocumentField::ALL[key as usize % FIELDS];
                let value = if key < 235 { raw % 65535 } else { raw };
                if lengths.insert(field, value) != oracle.insert(field, value) ||
                   lengths.len() != oracle.len() ||
                   DocumentField::ALL.iter().any(|&f| lengths.get(f) != oracle.get(&f).copied()) {
                    return false;
                }
            }
            serde_json::from_slice::<FieldLengths>(&serde_json::to_vec(&oracle).unwrap()).unwrap() == lengths &&
            serde_json::from_slice::<HashMap<DocumentField,usize>>(&serde_json::to_vec(&lengths).unwrap()).unwrap() == oracle
        }
    }
}
