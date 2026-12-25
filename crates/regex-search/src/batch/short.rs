//! A necessary condition for a bounded two-byte ASCII word. Non-ASCII
//! bytes may act as extra delimiters, so a positive still needs the regex.

use repo_reaper_search_kernel::{mark_key, may_have_key, triple_key};
use repo_reaper_text_kernel::{word_ends, word_lanes};

#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct ShortWords([u16; 16]);

fn keys([a, b]: [u8; 2]) -> [u16; 2] {
    let hash = triple_key(a, b, 0);
    [hash, hash >> 8]
}

impl ShortWords {
    pub(super) fn new(bytes: &[u8]) -> Self {
        let mut words = Self::default();
        let (chunks, tail) = bytes.as_chunks::<8>();
        let mut last = [0; 8];
        last[..tail.len()].copy_from_slice(tail);
        // The final zero delimiter closes a word at EOF even when the
        // length is a multiple of eight. Keep three lanes across chunks.
        let mut prior = 0;
        for (i, chunk) in chunks.iter().chain([&last]).enumerate() {
            let bits = prior | (u16::from(word_lanes(u64::from_le_bytes(*chunk))) << 3);
            let mut ends = word_ends(bits);
            while ends != 0 {
                let end = i * 8 + ends.trailing_zeros() as usize;
                words.record([bytes[end - 2], bytes[end - 1]]);
                ends &= ends - 1;
            }
            prior = bits >> 8;
        }
        words
    }

    #[inline]
    fn record(&mut self, word: [u8; 2]) {
        for key in keys(word) {
            mark_key(&mut self.0, key);
        }
    }

    pub(super) fn contains(&self, word: [u8; 2]) -> bool {
        keys(word).into_iter().all(|key| may_have_key(&self.0, key))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(bytes: &[u8]) -> ShortWords {
        let mut words = ShortWords::default();
        for word in bytes.split(|b| !(b.is_ascii_alphanumeric() || *b == b'_')) {
            if let &[a, b] = word {
                words.record([a, b]);
            }
        }
        words
    }

    #[test]
    fn spans_two_chunks_and_the_sentinel() {
        for pattern in 0u32..=u32::from(u16::MAX) {
            let bytes: [u8; 16] = std::array::from_fn(|i| {
                if pattern & (1 << i) == 0 {
                    b' '
                } else {
                    b'a' + i as u8
                }
            });
            assert_eq!(ShortWords::new(&bytes), reference(&bytes));
        }
    }

    quickcheck::quickcheck! {
        fn chunked_matches_scalar(bytes:Vec<u8>) -> bool {
            ShortWords::new(&bytes) == reference(&bytes)
        }
    }
}
