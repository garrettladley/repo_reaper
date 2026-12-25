//! Trigram candidate plans for regex patterns.
//!
//! A plan is a necessary condition on a document's trigrams. It never rejects a
//! document the pattern matches in, but it can admit one the pattern does not
//! match in, so candidates still need the real matcher.
//!
//! Patterns use `regex` syntax with its default flags. Trigrams are three
//! consecutive `char`s, not bytes.
//!
//! ```
//! use repo_reaper_regex_plan::{plan_admits, plan_pattern};
//!
//! let plan = plan_pattern(r"parse_\w+");
//! assert!(plan_admits(&plan, "fn parse_args()"));
//! assert!(!plan_admits(&plan, "fn main()"));
//!
//! // Admitted, although `\w+` has nothing to match.
//! assert!(plan_admits(&plan, "parse_"));
//! ```

use regex_syntax::hir::{Class, Hir, HirKind, Look, Repetition};
pub use repo_reaper_plan_kernel::{Plan, Shape, Trigram, plan};

/// Classes up to this size are enumerated, which covers case folding.
const MAX_CLASS_CHARS: usize = 8;
/// Copies of a repeated body spelled out before the repetition is summarized.
const MAX_UNROLLED_COPIES: u32 = 4;
/// Characters a repetition may spell out, bounding nested repetitions.
const MAX_UNROLLED_CHARS: usize = 64;

/// Returns a plan satisfied by every document the pattern matches in.
///
/// A pattern `regex` would reject matches nothing, but gets [`Plan::All`] so
/// that the matcher stays responsible for reporting the error. A pattern with
/// no usable trigram, such as `\w+` or `ab`, also gets [`Plan::All`]. A valid
/// pattern with no possible match, such as `[a&&b]`, gets an empty [`Plan::Or`], which no document
/// satisfies.
///
/// ```
/// use repo_reaper_regex_plan::{Plan, Trigram, plan_pattern};
///
/// let and = |trigrams: &[[char; 3]]| Plan::And(trigrams.iter().copied().map(Trigram).collect());
/// assert_eq!(
///     plan_pattern("read|write"),
///     Plan::Or(vec![
///         and(&[['e', 'a', 'd'], ['r', 'e', 'a']]),
///         and(&[['i', 't', 'e'], ['r', 'i', 't'], ['w', 'r', 'i']]),
///     ])
/// );
/// assert_eq!(plan_pattern(r"\w+"), Plan::All);
/// assert_eq!(plan_pattern("(unclosed"), Plan::All);
/// ```
#[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.regex.plan", level = "info", skip_all, fields(bytes = pattern.len())))]
pub fn plan_pattern(pattern: &str) -> Plan {
    match regex_syntax::parse(pattern) {
        Ok(hir) => plan(&shape(&hir)),
        Err(_) => Plan::All,
    }
}

/// Parse once for both the standard plan and one required contiguous
/// fragment. The fragment can be empty, including for alternation.
///
/// The plan equals [`plan_pattern`]'s. The fragment is the longest one found,
/// the last of equally long ones, and every match contains it. It is empty when none is known to be required.
/// An invalid pattern returns [`Plan::All`] and an empty fragment.
///
/// ```
/// use repo_reaper_regex_plan::{plan_pattern, plan_with_literal};
///
/// let pattern = "get_(?:user|team)_by_id";
/// let (plan, fragment) = plan_with_literal(pattern);
/// assert_eq!(plan, plan_pattern(pattern));
/// assert_eq!(fragment, "_by_id");
///
/// assert_eq!(plan_with_literal("user|team").1, "");
/// ```
pub fn plan_with_literal(pattern: &str) -> (Plan, String) {
    let Ok(hir) = regex_syntax::parse(pattern) else {
        return (Plan::All, String::new());
    };
    let shape = shape(&hir);
    let run = repo_reaper_plan_kernel::required_literal(&shape);
    (plan(&shape), run.iter().collect())
}

/// Recognize only two literal ASCII word bytes with a word boundary
/// on both sides. Either boundary mode excludes a neighboring ASCII
/// letter, digit or underscore. Leave every other shape unrestricted.
///
/// Returns the two bytes in pattern order, or `None` for any other pattern,
/// including an invalid one.
///
/// ```
/// use repo_reaper_regex_plan::short_word;
///
/// assert_eq!(short_word(r"\bfn\b"), Some(*b"fn"));
/// assert_eq!(short_word("fn"), None);
/// assert_eq!(short_word(r"\bfor\b"), None);
/// assert_eq!(short_word(r"\b(fn)\b"), None);
/// ```
pub fn short_word(pattern: &str) -> Option<[u8; 2]> {
    let hir = regex_syntax::parse(pattern).ok()?;
    let HirKind::Concat(parts) = hir.kind() else {
        return None;
    };
    let [before, word, after] = parts.as_slice() else {
        return None;
    };
    let boundary = |h: &Hir| matches!(h.kind(), HirKind::Look(Look::WordAscii | Look::WordUnicode));
    if !boundary(before) || !boundary(after) {
        return None;
    }
    let HirKind::Literal(bytes) = word.kind() else {
        return None;
    };
    let &[a, b] = bytes.0.as_ref() else {
        return None;
    };
    [a, b]
        .iter()
        .all(|c| c.is_ascii_alphanumeric() || *c == b'_')
        .then_some([a, b])
}

/// Returns the text of a pattern that matches one fixed string and nothing else.
///
/// Escapes and flags are already resolved in the text. Returns `None` for an
/// invalid or empty pattern, and for one with an assertion or capture group.
///
/// ```
/// use repo_reaper_regex_plan::literal_pattern;
///
/// assert_eq!(literal_pattern(r"main\.rs").as_deref(), Some("main.rs"));
/// assert_eq!(literal_pattern("main.rs"), None);
/// assert_eq!(literal_pattern("(main)"), None);
/// ```
pub fn literal_pattern(pattern: &str) -> Option<String> {
    let hir = regex_syntax::parse(pattern).ok()?;
    let HirKind::Literal(literal) = hir.kind() else {
        return None;
    };
    std::str::from_utf8(&literal.0).ok().map(str::to_string)
}

/// Sufficient conditions for searching complete lines independently. Every
/// match consumes at least one byte, cannot cross a line feed and depends
/// only on its own bytes. Reject assertions even in optional branches.
///
/// `false` means independence was not established. It is also the answer for
/// invalid patterns and patterns that have no possible match, such as `[a&&b]`.
///
/// ```
/// use repo_reaper_regex_plan::line_independent;
///
/// assert!(line_independent(r"fn .+\("));
/// assert!(!line_independent(r"fn\s+main")); // `\s` can match a line feed
/// assert!(!line_independent("a*")); // can match the empty string
/// assert!(!line_independent("^fn")); // looks outside the match
/// ```
pub fn line_independent(pattern: &str) -> bool {
    fn excludes_lf(hir: &Hir) -> bool {
        match hir.kind() {
            HirKind::Empty => true,
            HirKind::Look(_) => false,
            HirKind::Literal(s) => !s.0.contains(&b'\n'),
            HirKind::Class(Class::Bytes(c)) => {
                c.iter().all(|r| r.start() > b'\n' || r.end() < b'\n')
            }
            HirKind::Class(Class::Unicode(c)) => {
                c.iter().all(|r| r.start() > '\n' || r.end() < '\n')
            }
            HirKind::Repetition(_)
            | HirKind::Capture(_)
            | HirKind::Concat(_)
            | HirKind::Alternation(_) => hir.kind().subs().iter().all(excludes_lf),
        }
    }
    regex_syntax::parse(pattern).is_ok_and(|hir| {
        hir.properties().minimum_len().is_some_and(|n| n != 0) && excludes_lf(&hir)
    })
}

/// Checks a plan against a document directly, without an index.
///
/// Trigrams compare exactly, including case. Each one costs a scan of up to
/// the whole document.
///
/// ```
/// use repo_reaper_regex_plan::{Plan, Trigram, plan_admits};
///
/// let plan = Plan::And(vec![Trigram(['b', 'a', 'r']), Trigram(['f', 'o', 'o'])]);
/// assert!(plan_admits(&plan, "foo, then bar"));
/// assert!(!plan_admits(&plan, "foo, then Bar"));
///
/// assert!(plan_admits(&Plan::All, ""));
/// assert!(!plan_admits(&Plan::Or(vec![]), "foo"));
/// ```
pub fn plan_admits(plan: &Plan, content: &str) -> bool {
    fn admits(plan: &Plan, chars: &[char]) -> bool {
        match plan {
            Plan::All => true,
            Plan::And(trigrams) => trigrams
                .iter()
                .all(|trigram| chars.windows(3).any(|window| window == trigram.0)),
            Plan::Or(plans) => plans.iter().any(|plan| admits(plan, chars)),
            Plan::AllOf(plans) => plans.iter().all(|plan| admits(plan, chars)),
        }
    }
    admits(plan, &content.chars().collect::<Vec<_>>())
}

/// Over-approximates the texts a parsed regex can match.
///
/// Assertions become empty literals and capture groups disappear. A class of
/// more than 8 characters becomes [`Shape::Opaque`], as does anything that is
/// not UTF-8. Repetitions spell out at most 4 copies of their body.
///
/// ```
/// use repo_reaper_regex_plan::{Shape, shape};
///
/// let hir = regex_syntax::parse(r"id[xy]\d")?;
/// let literal = |text: &str| Shape::Literal(text.chars().collect());
/// assert_eq!(
///     shape(&hir),
///     Shape::Concat(vec![
///         literal("id"),
///         Shape::Alternate(vec![literal("x"), literal("y")]),
///         Shape::Opaque,
///     ])
/// );
/// # Ok::<(), Box<regex_syntax::Error>>(())
/// ```
pub fn shape(hir: &Hir) -> Shape {
    match hir.kind() {
        // Look-around restricts where a match can sit, never what it consumes.
        HirKind::Empty | HirKind::Look(_) => Shape::Literal(Vec::new()),
        HirKind::Literal(literal) => match std::str::from_utf8(&literal.0) {
            Ok(text) => Shape::Literal(text.chars().collect()),
            Err(_) => Shape::Opaque,
        },
        HirKind::Class(class) => class_shape(class),
        HirKind::Repetition(repetition) => repetition_shape(repetition),
        HirKind::Capture(capture) => shape(&capture.sub),
        HirKind::Concat(parts) => Shape::Concat(parts.iter().map(shape).collect()),
        HirKind::Alternation(branches) => Shape::Alternate(branches.iter().map(shape).collect()),
    }
}

fn class_shape(class: &Class) -> Shape {
    // Classes that match nothing are byte classes, even in Unicode mode.
    let class = match class {
        Class::Unicode(class) => class.clone(),
        Class::Bytes(class) => match class.to_unicode_class() {
            Some(class) => class,
            None => return Shape::Opaque,
        },
    };
    let count = class.iter().map(|range| range.len()).sum::<usize>();
    if count > MAX_CLASS_CHARS {
        return Shape::Opaque;
    }
    Shape::Alternate(
        class
            .iter()
            .flat_map(|range| range.start()..=range.end())
            .map(|char_| Shape::Literal(vec![char_]))
            .collect(),
    )
}

fn repetition_shape(repetition: &Repetition) -> Shape {
    if repetition.max == Some(0) {
        return Shape::Literal(Vec::new());
    }

    let body = shape(&repetition.sub);
    if repetition.min == 0 {
        let repeated = if repetition.max == Some(1) {
            body
        } else {
            Shape::AtLeastOnce(Box::new(body))
        };
        return Shape::Alternate(vec![Shape::Literal(Vec::new()), repeated]);
    }

    let affordable = MAX_UNROLLED_CHARS / size(&body);
    let copies = repetition
        .min
        .min(MAX_UNROLLED_COPIES)
        .min(affordable as u32)
        .max(1);
    let mut parts = vec![body; copies as usize];
    if repetition.max != Some(copies) {
        // Any extra copies go in the middle, keeping both edges precise.
        let middle = parts.len() / 2;
        parts[middle] = Shape::AtLeastOnce(Box::new(parts[middle].clone()));
    }
    Shape::Concat(parts)
}

fn size(shape: &Shape) -> usize {
    match shape {
        Shape::Opaque => 1,
        Shape::Literal(chars) => chars.len().max(1),
        Shape::Concat(shapes) | Shape::Alternate(shapes) => {
            1 + shapes.iter().map(size).sum::<usize>()
        }
        Shape::AtLeastOnce(body) => 1 + size(body),
    }
}

#[cfg(test)]
mod tests {
    use regex::Regex;

    use super::{Plan, Trigram, line_independent, literal_pattern, plan_admits, plan_pattern};

    fn and(trigrams: &[&str]) -> Plan {
        Plan::And(
            trigrams
                .iter()
                .map(|trigram| {
                    let chars = trigram.chars().collect::<Vec<_>>();
                    Trigram([chars[0], chars[1], chars[2]])
                })
                .collect(),
        )
    }

    #[test]
    fn plans_admit_text_the_hand_written_scanner_dropped() {
        for (pattern, text) in [
            (r"abcd+efg", "abcdddefg"),
            (r"abcd*efg", "abcefg"),
            (r"foobar{2}baz", "foobarrbaz"),
            (r"(?mi)foobar", "FOOBAR"),
            (r"(?si)foobar", "FooBar"),
            (r"(?x) foo bar", "foobar"),
            (r"\x41BCD", "ABCD"),
            (r"\pLabc", "zabc"),
        ] {
            assert!(Regex::new(pattern).unwrap().is_match(text), "{pattern}");
            assert!(plan_admits(&plan_pattern(pattern), text), "{pattern}");
        }
    }

    #[test]
    fn groups_contribute_trigrams() {
        assert_eq!(plan_pattern("(foobar)"), and(&["bar", "foo", "oba", "oob"]));
        assert_eq!(
            plan_pattern("(AKIA|ABIA)[0-9]{4}"),
            Plan::Or(vec![and(&["AKI", "KIA"]), and(&["ABI", "BIA"])])
        );
    }

    #[test]
    fn trigrams_span_group_and_quantifier_boundaries() {
        assert_eq!(plan_pattern("ab(c)de"), and(&["abc", "bcd", "cde"]));
        assert_eq!(plan_pattern("abc+d"), and(&["abc"]));
        assert_eq!(plan_pattern("ab{2}c"), and(&["abb", "bbc"]));
    }

    #[test]
    fn patterns_that_cannot_match_admit_nothing() {
        assert_eq!(plan_pattern("[a&&b]"), Plan::Or(Vec::new()));
    }

    #[test]
    fn only_nonempty_context_free_matches_stay_on_one_line() {
        for pattern in [
            r"a.+c",
            r"(?i)class +Foo",
            r"(?-u:[a-z])+",
            r"[^\n]+",
            r"(abc|β)+",
            r"\pL+",
        ] {
            assert!(line_independent(pattern), "{pattern}");
        }
        for pattern in [
            "",
            "[",
            r"\s+",
            r"a*",
            r"(?s:.)",
            r"x(\n)?",
            r"[^a]",
            r"^x",
            r"x$",
            r"\bfoo",
            r"(?m:^abc)",
            r"(?-u:[\x09-\x0B])",
        ] {
            assert!(!line_independent(pattern), "{pattern}");
        }
    }

    #[test]
    fn literal_patterns_are_recognized_after_parsing() {
        assert_eq!(literal_pattern("(?x) foo bar").as_deref(), Some("foobar"));
        assert_eq!(literal_pattern(r"a\.b").as_deref(), Some("a.b"));
        assert_eq!(literal_pattern("foo$"), None);
        assert_eq!(literal_pattern("fo+"), None);
    }

    #[test]
    fn mandatory_fragments_never_require_an_optional_or_alternative_word() {
        for (pattern, word) in [
            ("prefix[a-z]+_report_12", "_report_12"),
            ("foo(?:optional)?bar", "bar"),
            ("(?:(?:field_name)+|else)", ""),
            ("(?:prefix_value)+x", "prefix_value"),
            ("(?:abc|xyz)λ文", "λ文"),
            ("(", ""),
        ] {
            let (plan, fragment) = super::plan_with_literal(pattern);
            assert_eq!(plan, plan_pattern(pattern));
            assert_eq!(fragment, word, "{pattern}");
        }
    }
}
