//! One UTF-8 buffer per document. A repeated word only needs its ID.
//! Ranges are byte indices, so growing the buffer never invalidates them.

use std::ops::Range;

#[derive(Debug)]
pub(crate) struct TermBuffer<T> {
    bytes: String,
    rows: Vec<(Range<usize>, T)>,
}

impl<T> TermBuffer<T> {
    pub(super) fn with_capacity(capacity: usize) -> Self {
        Self {
            bytes: String::with_capacity(capacity * 8),
            rows: Vec::with_capacity(capacity),
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.rows.len()
    }

    #[inline]
    pub(super) fn push(&mut self, word: &str, value: T) -> usize {
        let id = self.rows.len();
        let start = self.bytes.len();
        self.bytes.push_str(word);
        self.rows.push((start..self.bytes.len(), value));
        id
    }

    #[inline]
    pub(super) fn word_bytes(&self, id: usize) -> &[u8] {
        &self.bytes.as_bytes()[self.rows[id].0.clone()]
    }

    #[inline]
    pub(super) fn value(&mut self, id: usize) -> &mut T {
        &mut self.rows[id].1
    }

    pub(super) fn map<U>(self, mut f: impl FnMut(T) -> U) -> TermBuffer<U> {
        TermBuffer {
            bytes: self.bytes,
            rows: self.rows.into_iter().map(|(key, v)| (key, f(v))).collect(),
        }
    }

    pub(crate) fn for_each(self, mut visit: impl FnMut(&str, T)) {
        for (key, value) in self.rows {
            visit(&self.bytes[key], value);
        }
    }

    #[cfg(test)]
    pub(super) fn iter(&self) -> impl Iterator<Item = (&str, &T)> {
        self.rows.iter().map(|(r, v)| (&self.bytes[r.clone()], v))
    }
}

#[cfg(test)]
mod tests {
    use super::TermBuffer;

    quickcheck::quickcheck! {
        fn appending_and_finishing_preserve_all_word_ranges(words: Vec<String>) -> bool {
            let mut buffer = TermBuffer::with_capacity(0);
            for (id, word) in words.iter().enumerate() {
                if buffer.push(word, id) != id {
                    return false;
                }
            }
            for (id, word) in words.iter().enumerate() {
                if buffer.word_bytes(id) != word.as_bytes() {
                    return false;
                }
                *buffer.value(id) += 1;
            }
            let mut output = Vec::new();
            buffer.map(|id| id * 2).for_each(|word, id| output.push((word.to_owned(), id)));
            output.into_iter().eq(words.into_iter().enumerate().map(|(i, w)| (w, (i+1)*2)))
        }
    }
}
