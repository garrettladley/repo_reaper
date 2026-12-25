//! Finding words in text and splitting identifiers into searchable parts.
//!
//! # Examples
//!
//! ```
//! use repo_reaper_tokenizer::identifier::{identifier_token_stream, lexemes};
//!
//! let tokens: Vec<_> = lexemes("conn.readFile()")
//!     .flat_map(identifier_token_stream)
//!     .collect();
//! assert_eq!(tokens, ["conn", "readfile", "read", "file"]);
//! ```

/// Returns whether `word` introduces a named declaration in a common language.
///
/// Matching is case-sensitive and covers the whole word. The Rust macro keyword
/// is `macro_rules!`, including the exclamation mark. Variable keywords such as
/// `let` and `const` don't count.
/// Shared by source scanning and short queries such as `class Widget`.
///
/// # Examples
///
/// ```
/// use repo_reaper_tokenizer::identifier::is_declaration_keyword;
///
/// assert!(is_declaration_keyword("class"));
/// assert!(is_declaration_keyword("macro_rules!"));
/// assert!(!is_declaration_keyword("Class"));
/// assert!(!is_declaration_keyword("let"));
/// ```
#[inline]
pub fn is_declaration_keyword(word: &str) -> bool {
    matches!(
        word,
        "fn" | "func"
            | "def"
            | "fun"
            | "function"
            | "struct"
            | "class"
            | "interface"
            | "type"
            | "enum"
            | "trait"
            | "impl"
            | "protocol"
            | "record"
            | "module"
            | "object"
            | "macro_rules!"
            | "union"
            | "namespace"
    )
}

/// The lowercase forms of one identifier, built by [`tokenize_identifier`].
///
/// # Examples
///
/// ```
/// use repo_reaper_tokenizer::{IdentifierTokens, tokenize_identifier};
///
/// assert_eq!(
///     tokenize_identifier("read_HTTPFile"),
///     Some(IdentifierTokens {
///         exact: "read_httpfile".to_owned(),
///         compound: "readhttpfile".to_owned(),
///         parts: vec!["read".to_owned(), "http".to_owned(), "file".to_owned()],
///     })
/// );
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdentifierTokens {
    /// The trimmed input in lowercase, with separators and punctuation kept.
    pub exact: String,
    /// All of `parts` joined without a separator.
    pub compound: String,
    /// Components in source order, including repeats. Never empty when returned
    /// by [`tokenize_identifier`].
    pub parts: Vec<String>,
}

/// Splits an identifier at separators and at ASCII case and digit changes.
///
/// A run of capitals followed by a lowercase letter ends before its last capital,
/// so `HTTPServer` gives `http` and `server`. Pass one identifier at a time: words
/// divided by other characters all land in the same `parts` list. A lone or
/// repeated trailing separator is itself a part. Returns `None` if the input has
/// no [lexeme characters](is_lexeme_char).
///
/// # Examples
///
/// ```
/// use repo_reaper_tokenizer::tokenize_identifier;
///
/// let tokens = tokenize_identifier("HTTPServer_v2").unwrap();
/// assert_eq!(tokens.exact, "httpserver_v2");
/// assert_eq!(tokens.compound, "httpserverv2");
/// assert_eq!(tokens.parts, ["http", "server", "v", "2"]);
///
/// assert_eq!(tokenize_identifier("::"), None);
/// ```
pub fn tokenize_identifier(identifier: &str) -> Option<IdentifierTokens> {
    let exact = identifier.trim().to_lowercase();
    if exact.is_empty() {
        return None;
    }

    let parts = lexemes(identifier)
        .flat_map(|word| component_ranges(word).map(move |range| word[range].to_lowercase()))
        .collect::<Vec<_>>();
    if parts.is_empty() {
        return None;
    }

    let compound = parts.join("");

    Some(IdentifierTokens {
        exact,
        compound,
        parts,
    })
}

/// Returns an identifier's exact form, compound form and parts, without repeats.
///
/// The order is that of the [`IdentifierTokens`] fields, keeping the first of any
/// equal tokens. The result is empty when [`tokenize_identifier`] returns `None`.
///
/// # Examples
///
/// ```
/// use repo_reaper_tokenizer::identifier_token_stream;
///
/// assert_eq!(
///     identifier_token_stream("user_id_user"),
///     ["user_id_user", "useriduser", "user", "id"]
/// );
/// assert_eq!(identifier_token_stream("parser"), ["parser"]);
/// ```
pub fn identifier_token_stream(identifier: &str) -> Vec<String> {
    let Some(tokens) = tokenize_identifier(identifier) else {
        return Vec::new();
    };

    let mut stream = Vec::with_capacity(tokens.parts.len() + 2);
    push_unique(&mut stream, tokens.exact);
    push_unique(&mut stream, tokens.compound);
    for part in tokens.parts {
        push_unique(&mut stream, part);
    }

    stream
}

/// Returns whether `c` can be part of a [lexeme](lexemes).
///
/// These are the Unicode `XID_Continue` characters plus the hyphen. They
/// include digits, combining marks and connector punctuation. Hyphens are
/// also useful for matching file names and command-line flags.
///
/// # Examples
///
/// ```
/// use repo_reaper_tokenizer::identifier::is_lexeme_char;
///
/// assert!("aé7_-".chars().all(is_lexeme_char));
/// assert!(!" .:$".chars().any(is_lexeme_char));
/// ```
#[inline]
pub fn is_lexeme_char(c: char) -> bool {
    c == '-' || unicode_ident::is_xid_continue(c)
}

/// Iterates over the longest runs of [lexeme characters](is_lexeme_char) in `text`.
///
/// Each item is a nonempty slice of `text`, in source order and original case.
///
/// # Examples
///
/// ```
/// use repo_reaper_tokenizer::lexemes;
///
/// let words: Vec<_> = lexemes("git log --max-count=5; user_id.len()").collect();
/// assert_eq!(words, ["git", "log", "--max-count", "5", "user_id", "len"]);
/// ```
pub fn lexemes(text: &str) -> impl Iterator<Item = &str> {
    scan(text).map(|word| word.raw)
}

const LOWER: u8 = 1;
const UPPER: u8 = 2;
const DIGIT: u8 = 4;
const JOIN: u8 = 8;
const UNICODE: u8 = 16;
const CASE_CHANGE: u8 = 32;

#[inline]
fn unicode_class(c: char) -> u8 {
    static PAGES: &[u8; ((char::MAX as usize >> 8) + 1) * 2] =
        include_bytes!(concat!(env!("OUT_DIR"), "/pages.bin"));
    static CLASSES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/classes.bin"));
    let code = c as usize;
    let i = (code >> 8) * 2;
    let page = u16::from_le_bytes([PAGES[i], PAGES[i + 1]]);
    let packed = CLASSES[usize::from(page) * 64 + (code & 255) / 4];
    repo_reaper_text_kernel::unicode_flags(packed, c as u32)
}

const BYTE_CLASS: [u8; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < table.len() {
        table[i] = match i as u8 {
            b'a'..=b'z' => LOWER,
            b'A'..=b'Z' => UPPER,
            b'0'..=b'9' => DIGIT,
            b'_' | b'-' => JOIN,
            128..=255 => UNICODE,
            _ => 0,
        };
        i += 1;
    }
    table
};

pub(crate) struct Word<'a> {
    pub raw: &'a str,
    classes: u8,
}

impl Word<'_> {
    pub fn is_compound(&self) -> bool {
        repo_reaper_text_kernel::may_split(self.classes)
    }

    pub fn unicode_lowercase(&self) -> bool {
        self.classes & CASE_CHANGE != 0
    }

    pub fn has_uppercase(&self) -> bool {
        self.classes & UPPER != 0
    }
}

/// Record which byte classes occurred while finding the next word so the
/// common lowercase case doesn't scan again for case or digit transitions.
pub(crate) fn scan(text: &str) -> impl Iterator<Item = Word<'_>> {
    let bytes = text.as_bytes();
    let mut pos = 0;
    std::iter::from_fn(move || {
        let mut start = pos;
        let mut classes = 0;
        while pos < bytes.len() {
            let end = pos;
            let mut class = BYTE_CLASS[bytes[pos] as usize];
            if class == UNICODE {
                let c = text[pos..].chars().next()?;
                pos += c.len_utf8();
                class = unicode_class(c);
            } else {
                pos += 1;
            }
            if class == 0 {
                if start != end {
                    return Some(Word {
                        raw: &text[start..end],
                        classes,
                    });
                }
                start = pos;
            } else {
                classes |= class;
            }
        }
        (start < pos).then(|| Word {
            raw: &text[start..],
            classes,
        })
    })
}

/// Byte offsets within a UTF-8 lexeme. Case and digit transitions are
/// recognized between ASCII characters. Separators work in any script.
pub(crate) fn component_ranges(word: &str) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
    let bytes = word.as_bytes();
    let mut start = 0;
    std::iter::from_fn(move || {
        while start < bytes.len() && matches!(bytes[start], b'_' | b'-') {
            start += 1;
            // A lone separator or a repeated trailing one is a token in the
            // original analyzer. Preserve its position for persisted phrases.
            if start == bytes.len() && (start == 1 || matches!(bytes[start - 2], b'_' | b'-')) {
                return Some(start - 1..start);
            }
        }
        if start == bytes.len() {
            return None;
        }
        let end = repo_reaper_text_kernel::component_end(bytes, start);
        let range = start..end;
        start = end;
        Some(range)
    })
}

/// Returns whether `word` mixes ASCII character classes or has a separator.
///
/// True for any `_` or `-`, for both letter cases together, or for a letter with
/// a digit. This is a cheap test that can accept words with a single component,
/// such as `Widget`. It looks at the whole string and ignores non-ASCII and
/// punctuation, so pass one word at a time.
///
/// # Examples
///
/// ```
/// use repo_reaper_tokenizer::has_identifier_shape;
///
/// for word in ["user_id", "readFile", "utf8", "Widget"] {
///     assert!(has_identifier_shape(word));
/// }
/// for word in ["parser", "HTTP", "2024"] {
///     assert!(!has_identifier_shape(word));
/// }
/// ```
pub fn has_identifier_shape(word: &str) -> bool {
    repo_reaper_text_kernel::may_split(
        word.bytes()
            .fold(0, |flags, byte| flags | BYTE_CLASS[byte as usize]),
    )
}

fn push_unique(tokens: &mut Vec<String>, token: String) {
    if !tokens.iter().any(|existing| existing == &token) {
        tokens.push(token);
    }
}

#[cfg(test)]
mod tests {
    use super::identifier_token_stream;

    #[test]
    fn every_non_ascii_scalar_matches_the_reference_predicates() {
        for c in '\u{80}'..=char::MAX {
            let expected = if !unicode_ident::is_xid_continue(c) {
                0
            } else if c.to_lowercase().ne(std::iter::once(c)) {
                super::CASE_CHANGE
            } else {
                super::UNICODE
            };
            assert_eq!(super::unicode_class(c), expected, "U+{:04X}", c as u32);
        }
    }

    #[test]
    fn byte_table_agrees_with_unicode_and_case_predicates() {
        for byte in 0..=127u8 {
            let class = super::BYTE_CLASS[byte as usize];
            assert_eq!(class != 0, super::is_lexeme_char(byte as char));
            assert_eq!(class == 1, byte.is_ascii_lowercase());
            assert_eq!(class == 2, byte.is_ascii_uppercase());
            assert_eq!(class == 4, byte.is_ascii_digit());
            assert_eq!(class == 8, matches!(byte, b'-' | b'_'));
        }
        assert!(
            super::BYTE_CLASS[128..]
                .iter()
                .all(|&c| c == super::UNICODE)
        );
    }

    quickcheck::quickcheck! {
        fn scan_agrees_with_character_splitting(text: String) -> bool {
            super::lexemes(&text).eq(text.split(|c| !super::is_lexeme_char(c)).filter(|s| !s.is_empty()))
        }

        fn scan_flags_agree_with_case_and_component_predicates(text: String) -> bool {
            super::scan(&text).all(|word| {
                let raw = word.raw;
                let lower = raw.bytes().any(|b| b.is_ascii_lowercase());
                let upper = raw.bytes().any(|b| b.is_ascii_uppercase());
                let digit = raw.bytes().any(|b| b.is_ascii_digit());
                let mixed = raw.contains(['-', '_']) || (upper && lower) || (digit && (upper || lower));
                let change = raw.chars().any(|c| !c.is_ascii() && c.to_lowercase().ne(std::iter::once(c)));
                word.has_uppercase() == upper && word.unicode_lowercase() == change
                    && word.is_compound() == mixed
            })
        }
    }

    #[test]
    fn splits_https_connection() {
        assert_eq!(
            identifier_token_stream("HTTPSConnection"),
            vec!["httpsconnection", "https", "connection"]
        );
    }

    #[test]
    fn splits_camel_case() {
        assert_eq!(
            identifier_token_stream("camelCase"),
            vec!["camelcase", "camel", "case"]
        );
    }

    #[test]
    fn preserves_snake_case_exact_form() {
        assert_eq!(
            identifier_token_stream("repo_reaper"),
            vec!["repo_reaper", "reporeaper", "repo", "reaper"]
        );
    }

    #[test]
    fn splits_digits_inside_identifier() {
        assert_eq!(
            identifier_token_stream("parse2Json"),
            vec!["parse2json", "parse", "2", "json"]
        );
    }

    #[test]
    fn splits_acronym_digit_identifier() {
        assert_eq!(
            identifier_token_stream("BM25Score"),
            vec!["bm25score", "bm", "25", "score"]
        );
    }

    #[test]
    fn preserves_kebab_case_exact_form() {
        assert_eq!(
            identifier_token_stream("query-id"),
            vec!["query-id", "queryid", "query", "id"]
        );
    }
}
