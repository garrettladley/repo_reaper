//! Locate bytes that may open a comment or a quoted fragment.

#[cfg(verus_only)]
use vstd::{bytes::*, prelude::*};

#[cfg(verus_only)]
verus! {
    pub open spec fn delimiter(b: u8) -> bool {
        b == 34 || b == 35 || b == 39 || b == 45 || b == 47 || b == 96
    }
}

#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures out == (word.wrapping_sub(0x0101_0101_0101_0101) & !word),
))]
fn zero_bytes(word: u64) -> u64 {
    word.wrapping_sub(0x0101_0101_0101_0101) & !word
}

#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures !out ==> (forall|k:u32| k < 8 ==> !delimiter(#[trigger] (((word >> ((k * 8) as u32)) & 0xff) as u8))),
))]
fn detect(word: u64) -> bool {
    // Fold apostrophe, quote and hash into one byte (also accepts '&').
    // A second mask combines dash and slash. Any zero lane in one of
    // the three comparisons sets a high bit after subtracting one per
    // lane. Cross-byte borrows can only add candidates.
    let quotes = (word & 0xfafa_fafa_fafa_fafa) ^ 0x2222_2222_2222_2222;
    let comments = (word & 0xfdfd_fdfd_fdfd_fdfd) ^ 0x2d2d_2d2d_2d2d_2d2d;
    let backticks = word ^ 0x6060_6060_6060_6060;
    let hits =
        (zero_bytes(quotes) | zero_bytes(comments) | zero_bytes(backticks)) & 0x8080_8080_8080_8080;
    proof! {
        if hits == 0 {
            assert forall|k: u32| k < 8 implies !delimiter(#[trigger] (((word >> ((k * 8) as u32)) & 0xff) as u8)) by {
                let b = ((word >> ((k*8) as u32)) & 0xff) as u8;
                assert(b != 34 && b != 35 && b != 39 && b != 45 && b != 47 && b != 96) by(bit_vector)
                    requires k < 8, b == ((word >> ((k*8) as u32)) & 0xff) as u8,
                        quotes == (word & 0xfafa_fafa_fafa_fafa) ^ 0x2222_2222_2222_2222,
                        comments == (word & 0xfdfd_fdfd_fdfd_fdfd) ^ 0x2d2d_2d2d_2d2d_2d2d,
                        backticks == word ^ 0x6060_6060_6060_6060,
                        ((quotes.wrapping_sub(0x0101_0101_0101_0101) & !quotes)
                            | (comments.wrapping_sub(0x0101_0101_0101_0101) & !comments)
                            | (backticks.wrapping_sub(0x0101_0101_0101_0101) & !backticks))
                            & 0x8080_8080_8080_8080u64 == 0;
            }
        }
    }
    hits != 0
}

#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    requires i + 8 <= bytes.len(),
    ensures !out ==> (forall|j:int| i <= j < i + 8 ==> !delimiter(#[trigger] bytes[j])),
))]
fn possible(bytes: &[u8], i: usize) -> bool {
    let mut block = [0; 8];
    block.copy_from_slice(&bytes[i..i + 8]);
    let word = u64::from_le_bytes(block);
    let hit = detect(word);
    proof! {
        if !hit {
            lemma_auto_spec_u64_to_from_le_bytes();
            spec_u64_to_le_bytes_to_open(word);
            assert(spec_u64_to_le_bytes_open(word) == block@);
            assert forall|j:int| i <= j < i+8 implies !delimiter(#[trigger] bytes[j]) by {
                let k = (j - i) as u32;
                assert(k < 8);
                let b = ((word >> ((k * 8) as u32)) & 0xff) as u8;
                assert(word >> 0u32 == word) by(bit_vector);
                assert(b == spec_u64_to_le_bytes_open(word)[k as int]);
                assert(block@[k as int] == bytes[j]);
                assert(b == bytes[j]);
                assert(!delimiter(b));
            }
        }
    }
    hit
}

/// Return the index of the first potential opener at or after `from`, or the
/// input length if there is none. The openers are `"`, `'`, `` ` ``, `#`, `-`
/// and `/`. The caller distinguishes actual delimiters from operators,
/// apostrophes and attributes.
///
/// A `from` past the end also returns the input length.
///
/// ```
/// use repo_reaper_text_kernel::next_delimiter;
///
/// let line = b"let x = a - b; // difference";
/// assert_eq!(next_delimiter(line, 0), 10); // a minus sign, which the caller rejects
/// assert_eq!(next_delimiter(line, 11), 15); // the comment
/// assert_eq!(next_delimiter(line, 17), line.len());
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        from <= bytes.len() ==> from <= out <= bytes.len(),
        from >= bytes.len() ==> out == bytes.len(),
        out < bytes.len() ==> delimiter(bytes[out as int]),
        forall|j:int| from <= j < out ==> !delimiter(#[trigger] bytes[j]),
))]
pub fn next_delimiter(bytes: &[u8], from: usize) -> usize {
    if from >= bytes.len() {
        return bytes.len();
    }
    let mut i = from;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            from <= i <= bytes.len(),
            forall|j:int| from <= j < i ==> !delimiter(#[trigger] bytes[j]),
        decreases bytes.len() - i,
    ))]
    while bytes.len() - i >= 8 {
        if possible(bytes, i) {
            break;
        }
        i += 8;
    }
    #[cfg_attr(verus_only, verus_spec(
        invariant
            from <= i <= bytes.len(),
            forall|j:int| from <= j < i ==> !delimiter(#[trigger] bytes[j]),
        decreases bytes.len() - i,
    ))]
    while i < bytes.len() {
        if matches!(bytes[i], b'"' | b'#' | b'\'' | b'-' | b'/' | b'`') {
            return i;
        }
        i += 1;
    }
    i
}

/// Length of a space- or tab-terminated candidate keyword. An assignment
/// before that boundary rules out a declaration or import keyword.
///
/// Returns `None` if a `=` comes first or no space or tab follows. Leading
/// whitespace gives `Some(0)`, so trim the line first.
///
/// ```
/// use repo_reaper_text_kernel::keyword_end;
///
/// assert_eq!(keyword_end(b"import os"), Some(6));
/// assert_eq!(keyword_end(b"count=1 + 2"), None);
/// assert_eq!(keyword_end(b"return"), None);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out matches Some(i) ==> (i < bytes.len()
            && (bytes[i as int] == 32 || bytes[i as int] == 9)
            && forall|j:int| 0 <= j < i ==> (
                #[trigger] bytes[j] != 32 && bytes[j] != 9 && bytes[j] != 61)),
        forall|i:int| 0 <= i < bytes.len()
            && (#[trigger] bytes[i] == 32 || bytes[i] == 9)
            && (forall|j:int| 0 <= j < i ==> (
                #[trigger] bytes[j] != 32 && bytes[j] != 9 && bytes[j] != 61))
            ==> out == Some(i as usize),
))]
pub fn keyword_end(bytes: &[u8]) -> Option<usize> {
    let mut i = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            i <= bytes.len(),
            forall|j:int| 0 <= j < i ==> (
                #[trigger] bytes[j] != 32 && bytes[j] != 9 && bytes[j] != 61),
        decreases bytes.len() - i,
    ))]
    while i < bytes.len() {
        match bytes[i] {
            b' ' | b'\t' => return Some(i),
            b'=' => return None,
            _ => i += 1,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(bytes: &[u8], from: usize) -> usize {
        (from..bytes.len())
            .find(|&i| b"\"#'-/`".contains(&bytes[i]))
            .unwrap_or(bytes.len())
    }

    #[test]
    fn each_byte_in_each_lane_including_cross_lane_borrows() {
        for fill in [0, b'!', b'&', b'a', 0xff] {
            for i in 0..16 {
                for value in u8::MIN..=u8::MAX {
                    let mut bytes = [fill; 17];
                    bytes[i] = value;
                    bytes[16] = b'#';
                    assert_eq!(next_delimiter(&bytes, 0), reference(&bytes, 0));
                }
            }
        }
        assert_eq!(next_delimiter(b"line", usize::MAX), 4);
    }

    quickcheck::quickcheck! {
        fn keyword_ends_on_whitespace_before_an_assignment(text: String) -> bool {
            let expected = text.split_once([' ', '\t'])
                .filter(|(word, _)| !word.contains('='))
                .map(|(word, _)| word.len());
            keyword_end(text.as_bytes()) == expected
        }

        fn matches_scalar_search(bytes: Vec<u8>, offset: u16) -> bool {
            let start = offset as usize % (bytes.len() + 2);
            next_delimiter(&bytes, start) == reference(&bytes, start)
        }
    }
}
