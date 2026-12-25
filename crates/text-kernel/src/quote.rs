//! First unescaped single or triple delimiter, with byte coordinates.

#[cfg(verus_only)]
use vstd::prelude::*;

#[cfg(verus_only)]
verus! {
    pub open spec fn closes(s: Seq<u8>, i: int, quote: u8, triple: bool) -> bool {
        &&& 0 <= i < s.len()
        &&& s[i] == quote
        &&& !triple || (i + 2 < s.len() && s[i + 1] == quote && s[i + 2] == quote)
    }

    pub open spec fn closing(s: Seq<u8>, i: int, quote: u8, triple: bool) -> Option<int>
        decreases s.len() + 1 - i,
    {
        if i < 0 || i >= s.len() { None }
        else if s[i] == 92 { closing(s, i + 2, quote, triple) }
        else if closes(s, i, quote, triple) { Some(i) }
        else { closing(s, i + 1, quote, triple) }
    }
}

/// Return the index of the first unescaped closing delimiter at or after
/// `start`, or `None` if the string stays open. With `triple`, the delimiter is
/// three consecutive `quote` bytes and the index is that of the first one.
///
/// A backslash consumes the next byte. A trailing backslash cannot close a
/// string. An ASCII delimiter starts and ends at UTF-8 character boundaries.
/// `start` belongs just after the opening delimiter, since an opener at `start`
/// would itself count as a closer.
///
/// ```
/// use repo_reaper_text_kernel::closing_quote;
///
/// let line = br#"print("a \"b\" c")"#;
/// let end = closing_quote(line, 7, b'"', false);
/// assert_eq!(end, Some(16));
/// assert_eq!(&line[7..16], br#"a \"b\" c"#);
///
/// let docstring = br#"one "two" three""" + rest"#;
/// assert_eq!(closing_quote(docstring, 0, b'"', true), Some(15));
/// assert_eq!(closing_quote(b"unfinished", 0, b'"', false), None);
/// ```
#[inline]
#[cfg_attr(verus_only, verus_spec(result =>
    ensures
        result.is_none() <==> closing(s@,start as int,quote,triple).is_none(),
        result matches Some(i) ==> (
            start <= i < s.len() &&
            closing(s@,start as int,quote,triple) == Some(i as int) &&
            closes(s@, i as int, quote, triple)
        ),
))]
pub fn closing_quote(s: &[u8], start: usize, quote: u8, triple: bool) -> Option<usize> {
    if start >= s.len() {
        return None;
    }
    let mut i = start;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            start <= i <= s.len(),
            closing(s@,start as int,quote,triple) == closing(s@,i as int,quote,triple),
        decreases s.len() - i,
    ))]
    while i < s.len() {
        proof! { reveal_with_fuel(closing, 2); }
        if s[i] == b'\\' {
            if s.len() - i < 2 {
                return None;
            }
            i += 2;
        } else if s[i] == quote
            && (!triple || (s.len() - i >= 3 && s[i + 1] == quote && s[i + 2] == quote))
        {
            return Some(i);
        } else {
            i += 1;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    quickcheck::quickcheck! {
        fn quote_search_agrees_with_backslash_parity(data: Vec<u8>, shift: u8, triple: bool) -> bool {
            let text: Vec<_> = data.iter().map(|b| [b'\\', b'"', b'x', 255][*b as usize % 4]).collect();
            let start = shift as usize % (text.len() + 2);
            let width = if triple { 3 } else { 1 };
            let expected = (start..text.len()).find(|&i| {
                text[i..].starts_with(&[b'"'; 3][..width])
                  && text[start..i].iter().rev().take_while(|b| **b == b'\\').count().is_multiple_of(2)
            });
            closing_quote(&text, start, b'"', triple) == expected
        }
    }

    #[test]
    fn arbitrary_start_is_safe() {
        assert_eq!(closing_quote(b"", usize::MAX, b'"', false), None);
        assert_eq!(closing_quote(b"\"\"\\", 0, b'"', true), None);
        assert_eq!(closing_quote(b"\\\"\"\"\"", 0, b'"', true), Some(2));
    }
}
