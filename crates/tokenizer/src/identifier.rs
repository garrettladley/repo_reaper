#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdentifierTokens {
    pub exact: String,
    pub compound: String,
    pub parts: Vec<String>,
}

pub fn tokenize_identifier(identifier: &str) -> Option<IdentifierTokens> {
    let exact = identifier.trim().to_lowercase();
    if exact.is_empty() {
        return None;
    }

    let parts = lexemes(identifier)
        .flat_map(|word| component_ranges(word).map(move |range| word[range].to_ascii_lowercase()))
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

pub fn lexemes(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-'))
        .filter(|word| !word.is_empty())
}

/// All offsets are byte offsets within a single ASCII lexeme.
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
        let end = repo_reaper_search_kernel::component_end(bytes, start);
        let range = start..end;
        start = end;
        Some(range)
    })
}

pub fn has_identifier_shape(word: &str) -> bool {
    let mut lower = false;
    let mut upper = false;
    let mut digit = false;
    for b in word.bytes() {
        if matches!(b, b'_' | b'-') {
            return true;
        }
        lower |= b.is_ascii_lowercase();
        upper |= b.is_ascii_uppercase();
        digit |= b.is_ascii_digit();
    }
    (lower && upper) || (digit && (lower || upper))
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
