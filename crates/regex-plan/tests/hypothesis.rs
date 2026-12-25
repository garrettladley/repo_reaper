//! Hypothesis tests of the planner. `HEGEL_TEST_CASES` sets the case count.

use std::cell::Cell;

use hegel::{Generator, Hegel, PrintableGenerator, Settings, TestCase, generators as gs};
use regex::Regex;
use repo_reaper_regex_plan::{plan_admits, plan_with_literal};

/// Returns the percentage of cases for which the test returned true.
fn run(name: &str, default_cases: u64, test: impl Fn(&TestCase) -> bool) -> u64 {
    let mut settings = Settings::new()
        .database(Some(
            concat!(env!("CARGO_TARGET_TMPDIR"), "/hegel").to_string(),
        ))
        .database_key(name);
    if std::env::var_os("HEGEL_TEST_CASES").is_none() {
        settings = settings.test_cases(default_cases);
    }
    let (cases, telling) = (Cell::new(0u64), Cell::new(0u64));
    Hegel::new(|tc: TestCase| {
        let was_telling = test(&tc);
        cases.set(cases.get() + 1);
        telling.set(telling.get() + u64::from(was_telling));
    })
    .settings(settings)
    .run();
    let percent = telling.get() * 100 / cases.get();
    println!("{name}: {} cases, {percent}% telling", cases.get());
    percent
}

/// Returns whether the text matched and the plan can reject something.
fn assert_sound(pattern: &str, text: &str) -> bool {
    let Ok(regex) = Regex::new(pattern) else {
        return false;
    };
    let (plan, required) = plan_with_literal(pattern);
    if repo_reaper_regex_plan::line_independent(pattern) {
        for found in regex.find_iter(text) {
            assert!(!found.is_empty() && !found.as_str().contains('\n'));
        }
    }
    if !regex.is_match(text) {
        return false;
    }
    assert!(
        text.contains(&required),
        "{pattern:?} did not require {required:?}"
    );
    assert!(
        plan_admits(&plan, text),
        "{pattern:?} matches {text:?}, which its plan rejects: {plan:?}"
    );
    !plan_admits(&plan, "")
}

/// `from_regex` takes Python's dialect, so patterns are written in both.
#[derive(Debug, Clone)]
struct Pattern {
    rust: String,
    python: String,
}

impl Pattern {
    fn new(rust: impl Into<String>, python: impl Into<String>) -> Self {
        Self {
            rust: rust.into(),
            python: python.into(),
        }
    }

    fn shared(pattern: impl Into<String>) -> Self {
        let pattern = pattern.into();
        Self::new(pattern.clone(), pattern)
    }

    fn map(self, wrap: impl Fn(&str) -> String) -> Self {
        Self::new(wrap(&self.rust), wrap(&self.python))
    }

    fn join(parts: &[Self], separator: &str) -> Self {
        let join = |side: fn(&Self) -> &str| {
            let sides = parts.iter().map(side).collect::<Vec<_>>();
            format!("(?:{})", sides.join(separator))
        };
        Self::new(join(|part| &part.rust), join(|part| &part.python))
    }
}

const SHARED_ATOMS: &[&str] = &[
    r"\d", r"\w", r"\s", r"\S", r"\W", ".", r"\x41", r"\u00e9", r"\.", r"\\", "[a-c]", "[b]",
    "[^a]", "[^a-c1]", "[σς]", "[-a]", r"[\]b]", r"\b", "^", "$", "()", "ſ", "K", "ẞ", "日",
];

const RUST_ATOMS: &[(&str, &str)] = &[
    (r"\pL", "[a-cé日]"),
    (r"\p{Greek}", "[σςΣ]"),
    (r"\PL", "[1 .]"),
    (r"\x{e9}", "é"),
    (r"\u{1F600}", "😀"),
    (r"\U0001F600", "😀"),
    ("[[:alpha:]]", "[a-cA-C]"),
    ("[a-d&&[^bc]]", "[ad]"),
    ("(?-u:[ab])", "[ab]"),
    (r"\z", r"\Z"),
];

const QUANTIFIERS: &[&str] = &[
    "*", "+", "?", "*?", "+?", "??", "{2}", "{3}", "{0}", "{0,2}", "{1,2}", "{2,}", "{5}", "{2,3}?",
];

fn word() -> impl PrintableGenerator<Pattern> {
    gs::text()
        .alphabet("abc")
        .min_size(1)
        .max_size(5)
        .map(Pattern::shared)
}

/// A quantified letter between literals, as in `abcd+efg`.
fn quantified_word() -> impl PrintableGenerator<Pattern> {
    hegel::compose!(|tc| {
        let before = tc.draw_silent(word());
        let quantifier = tc.draw_silent(gs::sampled_from(QUANTIFIERS));
        let after = tc.draw_silent(word());
        Pattern::shared(format!("{}{quantifier}{}", before.rust, after.rust))
    })
}

fn atom() -> impl PrintableGenerator<Pattern> {
    hegel::one_of!(
        word(),
        word(),
        quantified_word(),
        gs::sampled_from(SHARED_ATOMS).map(Pattern::shared),
        gs::sampled_from(RUST_ATOMS).map(|(rust, python)| Pattern::new(rust, python))
    )
}

fn pattern() -> impl PrintableGenerator<Pattern> {
    gs::recursive(atom(), |inner| {
        hegel::compose!(|tc| {
            match tc.draw_silent(gs::integers::<u8>().max_value(6)) {
                0..=2 => {
                    let parts = tc.draw_silent(gs::vecs(&inner).min_size(2).max_size(4));
                    Pattern::join(&parts, "")
                }
                3 => {
                    let parts = tc.draw_silent(gs::vecs(&inner).min_size(2).max_size(3));
                    Pattern::join(&parts, "|")
                }
                4 | 5 => {
                    let body = tc.draw_silent(&inner);
                    let quantifier = tc.draw_silent(gs::sampled_from(QUANTIFIERS));
                    let before = tc.draw_silent(word());
                    let after = tc.draw_silent(word());
                    Pattern::join(
                        &[
                            before,
                            body.map(|body| format!("(?:{body}){quantifier}")),
                            after,
                        ],
                        "",
                    )
                }
                _ => {
                    let flags =
                        tc.draw_silent(gs::sampled_from(&["i", "mi", "si", "x", "ix", "s", "-i"]));
                    let before = tc.draw_silent(word());
                    let body = tc.draw_silent(&inner);
                    // Python has no `(?i)` that starts midway, only the scoped form.
                    let scoped = format!("(?{flags}: {})", body.python);
                    let inline = tc.draw_silent(gs::booleans());
                    let body = Pattern::new(
                        if inline {
                            format!("(?:(?{flags}) {})", body.rust)
                        } else {
                            format!("(?{flags}: {})", body.rust)
                        },
                        scoped,
                    );
                    Pattern::join(&[before, body], "")
                }
            }
        })
    })
    .max_leaves(12)
}

#[test]
fn text_generated_from_the_pattern_is_admitted() {
    let telling = run("generated_from_pattern", 1500, |tc| {
        let pattern = tc.draw(pattern());
        let whole = tc.draw(gs::booleans());
        let text = tc.draw(gs::from_regex(&pattern.python).fullmatch(whole));
        assert_sound(&pattern.rust, &text)
    });
    assert!(telling >= 25, "only {telling}% of cases were telling");
}

/// Favours letters with irregular case folding.
fn cased() -> impl PrintableGenerator<char> {
    hegel::one_of!(
        gs::sampled_from(
            "akKsSiIıİſ\u{212a}åÅ\u{212b}ßẞµμΜσςΣθϑϴΘιͅΙιιωΩ\u{2126}ǅǆǄвᲀВꭰᎠᏸ𐐀𐐨ﬅﬆ"
                .chars()
                .collect::<Vec<_>>()
        ),
        gs::characters().categories(&["Lu", "Ll", "Lt"])
    )
}

#[test]
fn case_variants_are_admitted() {
    let telling = run("case_variants", 2000, |tc| {
        let word = tc
            .draw(gs::vecs(cased()).min_size(3).max_size(6))
            .into_iter()
            .collect::<String>();
        let python = format!("(?i:{word})");
        let rust = match tc.draw(gs::integers::<u8>().max_value(4)) {
            0 => format!("(?i){word}"),
            1 => format!("(?mi){word}"),
            2 => format!("(?:(?si){word})"),
            3 => format!("(?i:({word}))"),
            _ => format!(
                "(?i:{})",
                word.chars()
                    .map(|char_| format!("[{char_}]"))
                    .collect::<String>()
            ),
        };
        let whole = tc.draw(gs::booleans());
        let text = tc.draw(gs::from_regex(&python).fullmatch(whole));
        assert_sound(&rust, &text)
    });
    assert!(telling >= 40, "only {telling}% of cases were telling");
}

#[test]
fn unicode_literals_and_ranges_are_admitted() {
    let telling = run("unicode", 2000, |tc| {
        let before = tc.draw(gs::text().max_size(6));
        let after = tc.draw(gs::text().max_size(6));
        let start = tc.draw(gs::characters());
        let width = tc.draw(gs::integers::<u32>().max_value(12));
        let end = char::from_u32(start as u32 + width).unwrap_or(start);
        let quantifier = tc.draw(gs::sampled_from(&["", "", "+", "*", "?", "{2}", "{3,}"]));
        let flags = tc.draw(gs::sampled_from(&["", "i", "x"]));
        let pattern = format!(
            "(?{flags}:{}[{}-{}]{quantifier}{})",
            regex::escape(&before),
            regex::escape(&start.to_string()),
            regex::escape(&end.to_string()),
            regex::escape(&after),
        );
        let text = tc.draw(gs::from_regex(&pattern).fullmatch(false));
        assert_sound(&pattern, &text)
    });
    assert!(telling >= 40, "only {telling}% of cases were telling");
}
