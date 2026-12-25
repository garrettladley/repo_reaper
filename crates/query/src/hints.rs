//! Query evidence shared by file scoring, explanations and passage extraction.
use std::collections::{HashMap, HashSet};

use repo_reaper_tokenizer::{lexemes, tokenize_identifier};

/// Returns whether `name` ends in a dot and a suffix holding at least one letter.
///
/// A plausible source basename for path and line hints. This includes
/// dotfiles and avoids interpreting a numeric version as an extension.
/// Pass a basename: a dot in a directory name would count too.
///
/// ```
/// use repo_reaper_query::has_file_suffix;
///
/// assert!(has_file_suffix("lexer.rs"));
/// assert!(has_file_suffix(".env"));
/// assert!(!has_file_suffix("3.12"));
/// assert!(!has_file_suffix("Makefile"));
/// ```
pub fn has_file_suffix(name: &str) -> bool {
    name.rsplit_once('.')
        .is_some_and(|(_, suffix)| suffix.chars().any(char::is_alphabetic))
}

/// How an exact normalized word occurs in the query.
///
/// Flags combine every occurrence of the word, whatever its case.
///
/// ```
/// use repo_reaper_query::CodeHints;
///
/// let hints = CodeHints::parse("Fix readPacket\nThe packet is lost");
/// let name = &hints.exact["readpacket"];
/// assert!(name.in_title && name.symbol && name.anchor);
/// assert!(!hints.exact["packet"].in_title);
/// ```
#[derive(Clone, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub struct Mention {
    /// The word occurs in the heading. A query without a body is all heading.
    pub in_title: bool,
    /// Some spelling looks like a code name: it has an underscore, a lowercase
    /// ASCII letter before an uppercase one, or an ASCII letter before a digit.
    pub symbol: bool,
    /// Code search also emitted this standalone word from a named symbol.
    /// Set only by the code search constructors, for queries with a body.
    pub component: bool,
    /// A heading word eligible for positional evidence.
    /// It has at least three characters and is not a stop word.
    /// [`CodeHints::parse`] has no stop word list, so it skips that check.
    pub anchor: bool,
}

/// Original spelling, title, path and document intent evidence.
///
/// The heading is the first nonblank line, after skipping introductory lines
/// such as `Details:`, `## Tests` or `<context>`. The body is everything else.
/// Words are lowercased. File names and paths keep their case.
///
/// ```
/// use repo_reaper_query::CodeHints;
///
/// let hints = CodeHints::parse("Update docs for readPacket\nSee `next_token` in src/net.rs:80");
/// assert!(hints.wants_docs);
/// assert!(hints.title.contains("packet"));
/// assert!(hints.quoted.contains("next_token"));
/// assert_eq!(hints.paths["net.rs"], ["src/net.rs"]);
/// ```
#[derive(Clone, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub struct CodeHints {
    /// Heading words with the joined form and parts of each compound name.
    /// Empty when the query has no body.
    pub title: HashSet<String>,
    /// Every word of the query, lowercased but not split into parts.
    pub exact: HashMap<String, Mention>,
    /// Words between backticks. Spans longer than 96 bytes are skipped.
    pub quoted: HashSet<String>,
    /// The text has at least two nonblank lines.
    pub multiline: bool,
    inline_body: bool,
    /// Some word has an underscore, or a lowercase ASCII letter directly before
    /// an uppercase one.
    pub named_symbol: bool,
    /// A declaration keyword followed by a single name.
    /// Never set for a query with a body.
    pub declaration: bool,
    /// The heading names documentation, for example `docs`, `readme` or `changelog`.
    pub wants_docs: bool,
    /// The heading names tests, for example `test`, `specs` or `fixtures`.
    pub wants_tests: bool,
    /// The heading names configuration, for example `config`, `settings` or `manifest`.
    pub wants_config: bool,
    /// The heading names data files, for example `translations`, `locale` or `lockfile`.
    pub wants_resources: bool,
    /// Paths mentioned in the text, grouped by file name, in text order with repeats.
    /// Separators become `/` and leading ones are removed. Only the first 128
    /// dotted references are considered.
    pub paths: HashMap<String, Vec<String>>,
}

fn named_symbol(word: &str) -> bool {
    word.contains('_')
        || word
            .as_bytes()
            .windows(2)
            .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase())
}

/// All components of a source word borrow the same immutable slice.
/// Compare both address and length without scanning that word again.
#[derive(Default)]
pub(crate) struct SourceSymbol<'a>(Option<(&'a str, bool)>);

impl<'a> SourceSymbol<'a> {
    #[inline]
    fn classify(&mut self, word: &'a str) -> bool {
        if let Some((last, symbol)) = self.0
            && std::ptr::eq(last, word)
        {
            return symbol;
        }
        let symbol = named_symbol(word);
        self.0 = Some((word, symbol));
        symbol
    }
}

// Look through introductory lines without dropping them from the query.
// Keep multi-word Markdown summaries and qualified name prefixes intact.
fn introduction(line: &str) -> bool {
    let line = line.trim();
    if line.ends_with([':', '：']) && !line.ends_with("::") {
        return true;
    }
    if let Some(tag) = line.strip_prefix('<').and_then(|s| s.strip_suffix('>')) {
        return tag.starts_with(char::is_alphabetic)
            && tag
                .chars()
                .all(|c| c.is_alphanumeric() || matches!(c, '_' | '-'));
    }
    if line.starts_with('#') {
        let label = line.trim_start_matches('#');
        return label.starts_with(char::is_whitespace) && label.split_whitespace().nth(1).is_none();
    }
    false
}

fn mark_heading<'a>(
    first: &'a str,
    mut rest: impl Iterator<Item = &'a str>,
) -> impl Iterator<Item = (&'a str, bool)> {
    let mut next = Some(first);
    let mut pending = true;
    std::iter::from_fn(move || {
        let line = next?;
        next = rest.next();
        let heading = pending && (next.is_none() || !introduction(line));
        pending &= !heading;
        Some((line, heading))
    })
}

// A pasted issue can lose its newlines but retain a section heading,
// comment or code fence. Bound the inferred heading so a late example
// cannot turn the entire report into a title. Keep quoted queries intact.
fn inline_sections(line: &str) -> Option<(&str, &str)> {
    const LEAD: usize = 12;
    const MIN_WORDS: usize = 2 * LEAD;
    // Each word needs at least a byte and adjacent words need a separator.
    if line.len() < 2 * MIN_WORDS - 1 {
        return None;
    }
    let trimmed = line.trim();
    if (trimmed.starts_with('"') && trimmed.ends_with('"')) || !line.contains(['#', '`', '~', '<'])
    {
        return None;
    }
    let mut words = line.split_whitespace();
    words.clone().nth(MIN_WORDS - 1)?;
    let (before, section) = words.clone().enumerate().skip(2).find(|&(_, word)| {
        word == "#"
            || word.starts_with("##")
            || word.starts_with("<!--")
            || word.starts_with("```")
            || word.starts_with("~~~")
    })?;
    let body = if before > 2 * LEAD {
        words.nth(LEAD)?
    } else {
        section
    };
    Some(line.split_at(body.as_ptr().addr() - line.as_ptr().addr()))
}

impl CodeHints {
    /// True for a physical or inferred section following the heading.
    ///
    /// A single line of at least 24 words gets an inferred body when a Markdown
    /// heading, comment or code fence follows its opening words.
    ///
    /// ```
    /// use repo_reaper_query::CodeHints;
    ///
    /// assert!(!CodeHints::parse("packet lost").has_body());
    /// assert!(CodeHints::parse("packet lost\nafter a restart").has_body());
    ///
    /// let pasted = format!("packet lost ## Steps {}", "word ".repeat(20));
    /// let hints = CodeHints::parse(&pasted);
    /// assert!(hints.has_body() && !hints.multiline);
    /// ```
    pub fn has_body(&self) -> bool {
        self.multiline || self.inline_body
    }

    /// Collects evidence from raw query text without a stop word list.
    ///
    /// [`Mention::component`] stays false. Use
    /// [`AnalyzedQuery::new_code_search`](crate::AnalyzedQuery::new_code_search) to fill it in.
    ///
    /// ```
    /// use repo_reaper_query::CodeHints;
    ///
    /// let hints = CodeHints::parse("class Widget");
    /// assert!(hints.declaration);
    /// assert!(hints.exact["widget"].in_title);
    /// assert!(!hints.has_body());
    /// ```
    pub fn parse(text: &str) -> Self {
        Self::with_stop_words(text, None)
    }

    pub(crate) fn with_stop_words(text: &str, stop: Option<&HashSet<String>>) -> Self {
        let mut lines = text.lines().filter(|s| !s.trim().is_empty()).peekable();
        let first = lines.next().unwrap_or(text);
        let multiline = lines.peek().is_some();
        let sections = if multiline {
            None
        } else {
            inline_sections(first)
        };
        let (first, body) = sections.map_or((first, None), |(head, body)| (head, Some(body)));
        let mut names = CodeHints {
            multiline,
            inline_body: body.is_some(),
            ..CodeHints::default()
        };
        let words = mark_heading(first, body.into_iter().chain(lines))
            .flat_map(|(line, title)| lexemes(line).map(move |word| (word, title)));
        for (word, in_title) in words {
            let lower = word.to_lowercase();
            if in_title {
                names.note_title(word, &lower);
            }
            let anchor = in_title
                && lower.chars().nth(2).is_some()
                && !stop.is_some_and(|words| words.contains(&lower));
            let entry = names.exact.entry(lower).or_default();
            entry.anchor |= anchor;
            entry.in_title |= in_title;
            let symbol = named_symbol(word);
            names.named_symbol |= symbol;
            entry.symbol |= symbol
                || word
                    .as_bytes()
                    .windows(2)
                    .any(|w| w[0].is_ascii_alphabetic() && w[1].is_ascii_digit());
        }
        if !names.has_body() && names.exact.len() == 2 {
            let mut pair = first.split_ascii_whitespace();
            names.declaration = pair
                .next()
                .is_some_and(repo_reaper_tokenizer::identifier::is_declaration_keyword)
                && pair.next().is_some()
                && pair.next().is_none();
        }
        for quoted in text.split('`').skip(1).step_by(2).filter(|s| s.len() <= 96) {
            names.quoted.extend(lexemes(quoted).map(str::to_lowercase));
        }
        for reference in text
            .split(|c: char| {
                !(repo_reaper_tokenizer::identifier::is_lexeme_char(c)
                    || matches!(c, '/' | '\\' | '.'))
            })
            .filter(|s| s.contains('.') && s.len() < 1024)
            .take(128)
        {
            let path = reference
                .trim_start_matches(['/', '\\'])
                .trim_end_matches(['.', '/', '\\'])
                .replace('\\', "/");
            let file = path.rsplit('/').next().unwrap_or_default();
            if has_file_suffix(file) {
                names.paths.entry(file.to_owned()).or_default().push(path);
            }
        }
        names
    }

    /// Only credit words present in both streams. Exact words are
    /// collected first, so the order of the two spellings doesn't matter.
    #[inline]
    pub(crate) fn note_component<'a>(
        &mut self,
        source: &'a str,
        token: &str,
        symbol: &mut SourceSymbol<'a>,
    ) {
        if self.has_body()
            && self.named_symbol
            && token != source
            && symbol.classify(source)
            && let Some(mention) = self.exact.get_mut(token)
            && !mention.symbol
        {
            mention.component = true;
        }
    }

    fn note_title(&mut self, word: &str, lower: &str) {
        match lower {
            "docs" | "documentation" | "readme" | "tutorial" | "changelog" => {
                self.wants_docs = true
            }
            "translations" | "translation" | "locale" | "i18n" | "localization" | "lockfile" => {
                self.wants_resources = true
            }
            "test" | "tests" | "spec" | "specs" | "fixtures" => self.wants_tests = true,
            "config" | "configuration" | "configure" | "settings" | "manifest" => {
                self.wants_config = true
            }
            _ => {}
        }
        if self.has_body()
            && let Some(tokens) = tokenize_identifier(word)
        {
            self.title.extend([tokens.exact, tokens.compound]);
            self.title.extend(tokens.parts);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, ptr, thread};

    use repo_reaper_types::Term;

    use super::CodeHints;
    use crate::AnalyzedQuery;

    #[test]
    fn symbol_reuse_distinguishes_lengths_and_caches_negative_results() {
        let source = "prefixSuffix";
        let mut cache = super::SourceSymbol::default();
        for word in [
            source,
            source,
            &source[..6],
            &source[..6],
            source,
            &source[6..],
        ] {
            assert_eq!(cache.classify(word), super::named_symbol(word));
        }
    }

    #[test]
    fn collapsed_sections_preserve_literals_and_use_whole_words() {
        let title = "Заголовок 名称";
        for marker in ["##", "#", "<!--", "```rs", "~~~"] {
            let line = format!("{title}\u{3000}{marker} {}", "body ".repeat(21));
            let (head, body) = super::inline_sections(&line).unwrap();
            assert_eq!(head.trim(), title);
            assert!(body.starts_with(marker));
            let hints = CodeHints::parse(&line);
            assert!(hints.has_body());
            assert!(!hints.multiline);
            assert!(hints.exact["名称"].in_title);
            assert!(!hints.exact["body"].in_title);
            assert!(super::inline_sections(&format!("  \"{line}\" ")).is_none());
        }
        assert!(super::inline_sections(&format!("{title} ## {}", "body ".repeat(20))).is_none());
        assert!(super::inline_sections(&"long prose ".repeat(40)).is_none());
        assert!(super::inline_sections(&"Ref #12 ".repeat(40)).is_none());
    }

    #[test]
    fn introductory_lines_are_searchable_but_do_not_set_the_topic() {
        let text = "  <context> \r\n\n## Tests\nDetails：\n\nRebuild cacheEntry\nTrace follows";
        let hints = CodeHints::parse(text);
        assert!(!hints.wants_tests);
        assert!(hints.multiline);
        assert!(hints.title.contains("cache"));
        assert!(hints.exact["cacheentry"].anchor);
        for word in ["tests", "context", "details", "trace"] {
            assert!(!hints.exact[word].in_title);
            assert!(!hints.exact[word].anchor);
        }
    }

    #[test]
    fn preserve_complete_headings_and_single_line_searches() {
        for line in [
            "Type::",
            "# Two words",
            "#include",
            "<list<T>>",
            "<a> + <b>",
            "foo.rs:17",
        ] {
            assert!(!super::introduction(line), "{line}");
        }
        for line in ["## Changelog", "Details:", "<name>"] {
            let hints = CodeHints::parse(line);
            assert!(!hints.multiline);
            assert!(hints.exact.values().all(|m| m.in_title));
        }
        let only_labels = CodeHints::parse("Details:\n## Changelog");
        assert!(only_labels.wants_docs);
        assert!(only_labels.exact["changelog"].in_title);
    }

    #[test]
    fn declaration_hints_require_one_keyword_and_one_name() {
        for text in [
            "class Widget",
            " fn  parse_bytes ",
            "def\tencode",
            "protocol 名前",
        ] {
            assert!(CodeHints::parse(text).declaration, "{text}");
        }
        for text in [
            "fn",
            "class name name",
            "class\nWidget",
            "Widget class",
            "classification Widget",
        ] {
            assert!(!CodeHints::parse(text).declaration, "{text}");
        }
    }

    #[test]
    fn file_hints_preserve_leading_dots_and_unicode_extensions() {
        let hints = CodeHints::parse(r"Read .buildrc, src/.env:2 and .github\ci.設定. 2.1:55");
        assert_eq!(hints.paths[".buildrc"], [".buildrc"]);
        assert_eq!(hints.paths[".env"], ["src/.env"]);
        assert_eq!(hints.paths["ci.設定"], [".github/ci.設定"]);
        assert_eq!(hints.paths.len(), 3);
    }

    #[test]
    fn concurrent_readers_and_expansions_share_the_original_analysis() {
        let query =
            AnalyzedQuery::from_weights("read `packFile`\nsee lib/parse.rs:80", HashMap::new());
        let copy = query.clone();
        assert!(query.analysis.hints.get().is_none());
        assert!(copy.analysis.hints.get().is_none());
        thread::scope(|scope| {
            let first = scope.spawn(|| copy.code_hints());
            let other = query.code_hints();
            assert!(ptr::eq(first.join().unwrap(), other));
        });
        let mut expanded = query.clone();
        expanded.add_feedback_terms(HashMap::from([(Term("another".to_owned()), 2.0)]));
        assert!(ptr::eq(query.code_hints(), expanded.code_hints()));
        assert!(expanded.code_hints().quoted.contains("packfile"));
        assert!(!expanded.code_hints().exact.contains_key("another"));
        assert!(query.is_empty());
        assert!(!expanded.is_empty());
    }

    quickcheck::quickcheck! {
        fn inferred_sections_do_not_change_the_token_stream(head:String, tail:String, count:u8)->bool {
            let line = format!("{head} {} ## {tail} {}", "名前\t".repeat(usize::from(count%40)), "word ".repeat(22));
            let Some((title, body)) = super::inline_sections(&line) else {return true};
            let n=title.split_whitespace().count();
            (2..=24).contains(&n) && !body.is_empty() && [title, body].concat()==line
                && super::lexemes(title).chain(super::lexemes(body)).eq(super::lexemes(&line))
        }

        fn mark_one_heading_in_order(lines:Vec<String>) -> bool {
            let Some((first, rest)) = lines.split_first() else { return true };
            let picked = lines.iter().position(|s| !super::introduction(s)).unwrap_or(lines.len()-1);
            let actual = super::mark_heading(first, rest.iter().map(String::as_str));
            actual.eq(lines.iter().enumerate().map(|(i,s)| (s.as_str(), i == picked)))
        }

        fn memoized_hints_match_fresh_parsing(text:String,word:String)->bool {
            let mut query = AnalyzedQuery::from_weights(&text, HashMap::new());
            let expected=CodeHints::parse(&text);
            let before = query.code_hints() == &expected;
            query.add_feedback_terms(HashMap::from([(Term(word),1.0)]));
            before && query.code_hints() == &expected
        }
    }
}
