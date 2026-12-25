//! QuickCheck properties of the planner. `QUICKCHECK_TESTS` sets the case count.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use quickcheck::{Arbitrary, Gen, QuickCheck, TestResult, Testable};
use regex::Regex;
use regex_syntax::hir::{ClassUnicode, ClassUnicodeRange};
use repo_reaper_regex_plan::{
    Plan, Shape, Trigram, plan, plan_admits, plan_pattern, plan_with_literal,
};

fn check<T: Testable>(default_tests: u64, property: T) {
    let tests = std::env::var("QUICKCHECK_TESTS")
        .ok()
        .and_then(|tests| tests.parse().ok())
        .unwrap_or(default_tests);
    QuickCheck::new()
        .tests(tests)
        .max_tests(tests.saturating_mul(10))
        .quickcheck(property);
}

const CHARS: &[char] = &[
    'a', 'b', 'c', 'd', 'a', 'b', 'c', 'd', 'a', 'b', 'c', 'd', 'A', 'B', 'k', 'K', 's', '1', '_',
    ' ', '#', '.', '-', ']', '\\', '\n', '\u{212a}', 'ſ', 'é', 'É', 'σ', 'ς', 'Σ', 'ß', 'ẞ', 'İ',
    'ǆ', '日', '😀',
];

/// Atoms, each with characters it matches.
const ATOMS: &[(&str, &str)] = &[
    (".", "ab1é日😀"),
    (r"\d", "19٣"),
    (r"\D", "ab é"),
    (r"\w", "ab1_é日"),
    (r"\W", " .-😀"),
    (r"\s", " \n\u{a0}"),
    (r"\S", "ab1日"),
    (r"\pL", "abkéσ日"),
    (r"\PL", "1 .😀"),
    (r"\p{Lu}", "ABÉΣ"),
    (r"\p{Greek}", "σςΣ"),
    (r"\P{Greek}", "abc"),
    (r"[[:alpha:]]", "abcAB"),
    (r"[[:^alpha:]]", "1 _"),
    (r"[a-d&&[^bc]]", "ad"),
    (r"[a-d--b]", "acd"),
    (r"[a-c~~b-d]", "ad"),
    (r"[^\W\d]", "ab_"),
    (r"[\x61\u{62}]", "ab"),
    (r"[a&&b]", ""),
    (r"(?-u:\w)", "ab1"),
    (r"(?-u:[bc])", "bc"),
    (r"(?-u:\x61)", "a"),
];

const LOOKS: &[&str] = &[
    "^",
    "$",
    r"\b",
    r"\B",
    r"\A",
    r"\z",
    r"\<",
    r"\>",
    r"\b{start-half}",
    "(?-u:\\b)",
];

const FLAGS: &[&str] = &[
    "i", "x", "m", "mi", "si", "U", "s", "R", "ix", "-i", "s-i", "i-x", "-x", "Ui",
];

/// Ignored under `(?x)` and literal otherwise.
const BLANKS: &[&str] = &[" ", "\n", "# a{b\n"];

#[derive(Debug, Clone)]
enum Node {
    Char(char, Spelling),
    Atom(usize),
    Class { negated: bool, items: Vec<Item> },
    Look(usize),
    Blank(usize),
    SetFlags(usize),
    Group(Group, Box<Node>),
    Repeat(Box<Node>, u32, Option<u32>, bool),
    Concat(Vec<Node>),
    Alternate(Vec<Node>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Spelling {
    Plain,
    HexTwo,
    HexBraced,
    UnicodeFour,
    UnicodeBraced,
}

#[derive(Debug, Clone, Copy)]
enum Item {
    One(char),
    Range(char, char),
}

#[derive(Debug, Clone, Copy)]
enum Group {
    NonCapturing,
    Capturing,
    Named,
    Flags(usize),
}

#[derive(Debug, Clone, Copy, Default)]
struct Flags {
    ignore_case: bool,
    dot_all: bool,
    extended: bool,
}

impl Flags {
    fn apply(&mut self, flags: &str) {
        let mut on = true;
        for flag in flags.chars() {
            match flag {
                '-' => on = false,
                'i' => self.ignore_case = on,
                's' => self.dot_all = on,
                'x' => self.extended = on,
                _ => {}
            }
        }
    }
}

struct Choices<'a> {
    bytes: &'a [u8],
    next: usize,
}

impl Choices<'_> {
    fn below(&mut self, bound: usize) -> usize {
        if self.bytes.is_empty() {
            return 0;
        }
        let choice = self.bytes[self.next % self.bytes.len()] as usize;
        self.next += 1;
        choice % bound
    }

    fn pick(&mut self, chars: &[char]) -> Option<char> {
        (!chars.is_empty()).then(|| chars[self.below(chars.len())])
    }
}

fn below(g: &mut Gen, bound: usize) -> usize {
    usize::arbitrary(g) % bound
}

fn pick<T: Copy>(g: &mut Gen, options: &[T]) -> T {
    options[below(g, options.len())]
}

fn letter(g: &mut Gen) -> char {
    pick(g, &['a', 'b', 'c', 'd'])
}

fn folded(char_: char) -> Vec<char> {
    let mut class = ClassUnicode::new([ClassUnicodeRange::new(char_, char_)]);
    class.case_fold_simple();
    class
        .iter()
        .flat_map(|range| range.start()..=range.end())
        .collect()
}

impl Node {
    fn random(g: &mut Gen, depth: usize) -> Self {
        let leaf = depth == 0 || below(g, 5) < 2;
        if leaf {
            return match below(g, 20) {
                0..=9 => Self::Concat(
                    (0..1 + below(g, 5))
                        .map(|_| Self::Char(letter(g), Spelling::Plain))
                        .collect(),
                ),
                10..=12 => Self::Char(
                    pick(g, CHARS),
                    pick(
                        g,
                        &[
                            Spelling::Plain,
                            Spelling::HexTwo,
                            Spelling::HexBraced,
                            Spelling::UnicodeFour,
                            Spelling::UnicodeBraced,
                        ],
                    ),
                ),
                13 | 14 => Self::Atom(below(g, ATOMS.len())),
                15 | 16 => Self::Class {
                    negated: below(g, 4) == 0,
                    items: (0..1 + below(g, 4))
                        .map(|_| match below(g, 4) {
                            0 => {
                                let (x, y) = (letter(g), letter(g));
                                Item::Range(x.min(y), x.max(y))
                            }
                            _ => Item::One(pick(g, CHARS)),
                        })
                        .collect(),
                },
                17 => Self::Look(below(g, LOOKS.len())),
                18 => Self::Blank(below(g, BLANKS.len())),
                _ => Self::SetFlags(below(g, FLAGS.len())),
            };
        }
        match below(g, 24) {
            0..=8 => Self::Concat(Self::several(g, depth, 4)),
            9..=12 => Self::Alternate(Self::several(g, depth, 3)),
            // Crosses the planner's caps.
            13 => Self::Alternate(
                (0..12 + below(g, 12))
                    .map(|_| {
                        Self::Concat(
                            (0..1 + below(g, 4))
                                .map(|_| Self::Char(letter(g), Spelling::Plain))
                                .collect(),
                        )
                    })
                    .collect(),
            ),
            14 => Self::Concat(
                (0..60 + below(g, 20))
                    .map(|_| Self::Char(letter(g), Spelling::Plain))
                    .collect(),
            ),
            15..=18 => {
                let group = match below(g, 4) {
                    0 => Group::NonCapturing,
                    1 => Group::Capturing,
                    2 => Group::Named,
                    _ => Group::Flags(below(g, FLAGS.len())),
                };
                Self::Group(group, Box::new(Self::random(g, depth - 1)))
            }
            _ => {
                let min = pick(g, &[0, 0, 1, 1, 2, 3, 4, 5, 9]);
                let max = pick(g, &[None, Some(min), Some(min + 1), Some(min + 3)]);
                let body = if bool::arbitrary(g) {
                    Self::Char(letter(g), Spelling::Plain)
                } else {
                    Self::random(g, depth - 1)
                };
                Self::Repeat(Box::new(body), min, max, bool::arbitrary(g))
            }
        }
    }

    fn several(g: &mut Gen, depth: usize, max: usize) -> Vec<Self> {
        (0..2 + below(g, max - 1))
            .map(|_| Self::random(g, depth - 1))
            .collect()
    }

    fn render(&self, out: &mut String, names: &mut usize) {
        match self {
            Self::Char(char_, spelling) => {
                let code = *char_ as u32;
                match spelling {
                    Spelling::HexTwo if code <= 0xff => out.push_str(&format!(r"\x{code:02X}")),
                    Spelling::HexBraced => out.push_str(&format!(r"\x{{{code:x}}}")),
                    Spelling::UnicodeFour if code <= 0xffff => {
                        out.push_str(&format!(r"\u{code:04x}"));
                    }
                    Spelling::UnicodeBraced => out.push_str(&format!(r"\u{{{code:X}}}")),
                    _ if *char_ == '\n' => out.push_str(r"\n"),
                    _ if char_.is_ascii_punctuation() && *char_ != '_' || *char_ == ' ' => {
                        out.push('\\');
                        out.push(*char_);
                    }
                    _ => out.push(*char_),
                }
            }
            Self::Atom(atom) => out.push_str(ATOMS[*atom].0),
            Self::Class { negated, items } => {
                out.push_str(if *negated { "[^" } else { "[" });
                for item in items {
                    match item {
                        Item::One(char_) => {
                            Self::Char(*char_, Spelling::Plain).render(out, names);
                        }
                        Item::Range(start, end) => out.push_str(&format!("{start}-{end}")),
                    }
                }
                out.push(']');
            }
            Self::Look(look) => out.push_str(LOOKS[*look]),
            Self::Blank(blank) => out.push_str(BLANKS[*blank]),
            Self::SetFlags(flags) => out.push_str(&format!("(?{})", FLAGS[*flags])),
            Self::Group(group, body) => {
                match group {
                    Group::NonCapturing => out.push_str("(?:"),
                    Group::Capturing => out.push('('),
                    Group::Named => {
                        let p = if names.is_multiple_of(2) { "P" } else { "" };
                        out.push_str(&format!("(?{p}<g{names}>"));
                        *names += 1;
                    }
                    Group::Flags(flags) => out.push_str(&format!("(?{}:", FLAGS[*flags])),
                }
                body.render(out, names);
                out.push(')');
            }
            Self::Repeat(body, min, max, lazy) => {
                let atom = matches!(
                    **body,
                    Self::Char(..) | Self::Atom(_) | Self::Class { .. } | Self::Group(..)
                );
                body.render_within(out, names, !atom);
                match (min, max) {
                    (0, None) => out.push('*'),
                    (1, None) => out.push('+'),
                    (0, Some(1)) => out.push('?'),
                    (min, None) => out.push_str(&format!("{{{min},}}")),
                    (min, Some(max)) if min == max => out.push_str(&format!("{{{min}}}")),
                    (min, Some(max)) => out.push_str(&format!("{{{min},{max}}}")),
                }
                if *lazy {
                    out.push('?');
                }
            }
            Self::Concat(parts) => {
                for part in parts {
                    part.render_within(out, names, part.is_compound());
                }
            }
            Self::Alternate(branches) => {
                for (i, branch) in branches.iter().enumerate() {
                    if i > 0 {
                        out.push('|');
                    }
                    branch.render_within(out, names, branch.is_compound());
                }
            }
        }
    }

    fn render_within(&self, out: &mut String, names: &mut usize, wrap: bool) {
        if wrap {
            out.push_str("(?:");
        }
        self.render(out, names);
        if wrap {
            out.push(')');
        }
    }

    /// Whether the node needs its own group inside a larger node.
    fn is_compound(&self) -> bool {
        match self {
            Self::Alternate(_) => true,
            Self::Concat(parts) => !parts.iter().all(|part| matches!(part, Self::Char(..))),
            _ => false,
        }
    }

    /// Appends a text the node should match, ignoring look-around.
    fn derive(&self, choices: &mut Choices, flags: &mut Flags, out: &mut String) -> Option<()> {
        match self {
            Self::Char(char_, _) => out.push(if flags.ignore_case {
                choices.pick(&folded(*char_))?
            } else {
                *char_
            }),
            Self::Atom(atom) => {
                let (pattern, texts) = ATOMS[*atom];
                if pattern == "." && flags.dot_all && choices.below(2) == 1 {
                    out.push('\n');
                } else {
                    out.push(choices.pick(&texts.chars().collect::<Vec<_>>())?);
                }
            }
            Self::Class { negated, items } => {
                let mut members = items
                    .iter()
                    .flat_map(|item| match *item {
                        Item::One(char_) => char_..=char_,
                        Item::Range(start, end) => start..=end,
                    })
                    .collect::<Vec<_>>();
                if flags.ignore_case {
                    members = members.into_iter().flat_map(folded).collect();
                }
                if *negated {
                    let excluded = members;
                    members = CHARS.to_vec();
                    members.retain(|char_| !excluded.contains(char_));
                }
                out.push(choices.pick(&members)?);
            }
            Self::Look(_) => {}
            Self::Blank(blank) => {
                if !flags.extended {
                    out.push_str(BLANKS[*blank]);
                }
            }
            Self::SetFlags(set) => flags.apply(FLAGS[*set]),
            Self::Group(group, body) => {
                let mut inner = *flags;
                if let Group::Flags(set) = group {
                    inner.apply(FLAGS[*set]);
                }
                body.derive(choices, &mut inner, out)?;
            }
            Self::Repeat(body, min, max, _) => {
                let extra = max.map_or(2, |max| max - min).min(2) as usize;
                for _ in 0..*min as usize + choices.below(extra + 1) {
                    body.derive(choices, &mut flags.clone(), out)?;
                }
            }
            Self::Concat(parts) => {
                for part in parts {
                    part.derive_within(choices, flags, out)?;
                }
            }
            Self::Alternate(branches) => {
                // Flags set in one branch carry over to later ones.
                let texts = branches
                    .iter()
                    .filter_map(|branch| {
                        let mut text = String::new();
                        branch
                            .derive_within(choices, flags, &mut text)
                            .map(|()| text)
                    })
                    .collect::<Vec<_>>();
                if texts.is_empty() {
                    return None;
                }
                out.push_str(&texts[choices.below(texts.len())]);
            }
        }
        Some(())
    }

    fn derive_within(
        &self,
        choices: &mut Choices,
        flags: &mut Flags,
        out: &mut String,
    ) -> Option<()> {
        if self.is_compound() {
            self.derive(choices, &mut flags.clone(), out)
        } else {
            self.derive(choices, flags, out)
        }
    }

    fn shrunk(&self) -> Vec<Self> {
        match self {
            Self::Char('a', Spelling::Plain) => Vec::new(),
            Self::Char(char_, Spelling::Plain) => ['a', 'b', 'c', 'd']
                .into_iter()
                .take_while(|simpler| simpler != char_)
                .map(|simpler| Self::Char(simpler, Spelling::Plain))
                .collect(),
            Self::Char(char_, _) => vec![Self::Char(*char_, Spelling::Plain)],
            Self::Atom(_) | Self::Look(_) | Self::Blank(_) => Vec::new(),
            Self::SetFlags(flags) => simpler_flags(*flags).map(Self::SetFlags).collect(),
            Self::Class { negated, items } => {
                let mut out = Vec::new();
                if *negated {
                    out.push(Self::Class {
                        negated: false,
                        items: items.clone(),
                    });
                }
                if let [Item::One(char_)] = items[..] {
                    out.push(Self::Char(char_, Spelling::Plain));
                }
                if items.len() > 1 {
                    out.extend(without_each(items).map(|items| Self::Class {
                        negated: *negated,
                        items,
                    }));
                }
                out
            }
            Self::Group(group, body) => {
                let mut out = vec![(**body).clone()];
                if let Group::Flags(flags) = group {
                    out.extend(
                        simpler_flags(*flags).map(|flags| {
                            Self::Group(Group::Flags(flags), Box::new((**body).clone()))
                        }),
                    );
                }
                out.extend(
                    body.shrunk()
                        .into_iter()
                        .map(|body| Self::Group(*group, Box::new(body))),
                );
                out
            }
            Self::Repeat(body, min, max, lazy) => {
                let mut out = vec![(**body).clone()];
                let mut simpler = |min, max, lazy| {
                    out.push(Self::Repeat(Box::new((**body).clone()), min, max, lazy));
                };
                if *lazy {
                    simpler(*min, *max, false);
                }
                if *min > 0 {
                    simpler(min - 1, max.map(|max| max - 1), *lazy);
                }
                if max.is_some_and(|max| max > *min) {
                    simpler(*min, max.map(|max| max - 1), *lazy);
                }
                out.extend(
                    body.shrunk()
                        .into_iter()
                        .map(|body| Self::Repeat(Box::new(body), *min, *max, *lazy)),
                );
                out
            }
            Self::Concat(parts) => shrunk_list(parts, Self::Concat),
            Self::Alternate(branches) => shrunk_list(branches, Self::Alternate),
        }
    }
}

fn simpler_flags(flags: usize) -> impl Iterator<Item = usize> {
    (0..FLAGS.len()).filter(move |&other| {
        FLAGS[other].len() < FLAGS[flags].len() && FLAGS[flags].contains(FLAGS[other])
    })
}

fn without_each<T: Clone>(items: &[T]) -> impl Iterator<Item = Vec<T>> {
    (0..items.len()).map(|skipped| {
        let mut items = items.to_vec();
        items.remove(skipped);
        items
    })
}

fn shrunk_list(parts: &[Node], build: fn(Vec<Node>) -> Node) -> Vec<Node> {
    let mut out = parts.to_vec();
    if parts.len() > 3 {
        let (left, right) = parts.split_at(parts.len() / 2);
        out.extend([build(left.to_vec()), build(right.to_vec())]);
    }
    if parts.len() > 1 {
        out.extend(without_each(parts).map(build));
    }
    for (i, part) in parts.iter().enumerate() {
        out.extend(part.shrunk().into_iter().map(|part| {
            let mut parts = parts.to_vec();
            parts[i] = part;
            build(parts)
        }));
    }
    out
}

#[derive(Clone)]
struct Case {
    node: Node,
    choices: Vec<u8>,
    before: String,
    after: String,
}

impl Case {
    fn pattern(&self) -> String {
        let mut out = String::new();
        self.node.render(&mut out, &mut 0);
        out
    }

    fn derived(&self) -> Option<String> {
        let mut choices = Choices {
            bytes: &self.choices,
            next: 0,
        };
        let mut out = String::new();
        self.node
            .derive(&mut choices, &mut Flags::default(), &mut out)?;
        Some(out)
    }

    fn texts(&self) -> Vec<String> {
        match self.derived() {
            Some(text) => {
                let document = format!("{}{text}{}", self.before, self.after);
                vec![text, document]
            }
            None => vec![self.before.clone()],
        }
    }
}

impl std::fmt::Debug for Case {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "pattern {:?} on {:?}, planned as {:?}",
            self.pattern(),
            self.texts(),
            plan_pattern(&self.pattern())
        )
    }
}

fn context(g: &mut Gen) -> String {
    (0..below(g, 6)).map(|_| pick(g, CHARS)).collect()
}

impl Arbitrary for Case {
    fn arbitrary(g: &mut Gen) -> Self {
        let depth = 1 + below(g, 4);
        Self {
            node: Node::random(g, depth),
            choices: (0..1 + below(g, 24)).map(|_| u8::arbitrary(g)).collect(),
            before: context(g),
            after: context(g),
        }
    }

    fn shrink(&self) -> Box<dyn Iterator<Item = Self>> {
        let nodes = {
            let case = self.clone();
            self.node.shrunk().into_iter().map(move |node| Self {
                node,
                ..case.clone()
            })
        };
        let choices = {
            let case = self.clone();
            self.choices.shrink().map(move |choices| Self {
                choices,
                ..case.clone()
            })
        };
        let contexts = {
            let case = self.clone();
            (self.before.clone(), self.after.clone())
                .shrink()
                .map(move |(before, after)| Self {
                    before,
                    after,
                    ..case.clone()
                })
        };
        Box::new(nodes.chain(choices).chain(contexts))
    }
}

/// Whether the plan rules out any document at all.
fn is_selective(plan: &Plan) -> bool {
    !plan_admits(plan, "")
}

#[derive(Default)]
struct Coverage {
    cases: AtomicU64,
    matched: AtomicU64,
    selective: AtomicU64,
}

impl Coverage {
    const fn new() -> Self {
        Self {
            cases: AtomicU64::new(0),
            matched: AtomicU64::new(0),
            selective: AtomicU64::new(0),
        }
    }

    fn assert_at_least(&self, matched_percent: u64, selective_percent: u64) {
        let cases = self.cases.load(Relaxed);
        let matched = self.matched.load(Relaxed) * 100 / cases;
        let selective = self.selective.load(Relaxed) * 100 / cases;
        println!("{cases} cases, {matched}% matched, {selective}% matched a selective plan");
        assert!(matched >= matched_percent, "only {matched}% matched");
        assert!(
            selective >= selective_percent,
            "only {selective}% matched a selective plan"
        );
    }
}

fn soundness(pattern: &str, texts: &[String], coverage: &Coverage) -> TestResult {
    let Ok(regex) = Regex::new(pattern) else {
        return TestResult::discard();
    };
    let (plan, required) = plan_with_literal(pattern);
    let separate = repo_reaper_regex_plan::line_independent(pattern);
    let mut matched = false;
    for text in texts {
        if separate {
            let rows = text.split_inclusive('\n').scan(0usize, |offset, row| {
                let start = *offset;
                *offset += row.len();
                Some(
                    regex
                        .find_iter(row)
                        .map(move |m| start + m.start()..start + m.end()),
                )
            });
            if !rows.flatten().eq(regex.find_iter(text).map(|m| m.range())) {
                return TestResult::error(format!("split changed {pattern:?} on {text:?}"));
            }
        }
        if regex.is_match(text) {
            matched = true;
            if !plan_admits(&plan, text) || !text.contains(&required) {
                return TestResult::error(format!("{pattern:?} dropped {text:?}: {plan:?}"));
            }
        }
    }
    coverage.cases.fetch_add(1, Relaxed);
    coverage.matched.fetch_add(matched.into(), Relaxed);
    coverage
        .selective
        .fetch_add((matched && is_selective(&plan)).into(), Relaxed);
    TestResult::passed()
}

#[test]
fn a_matching_document_is_always_admitted() {
    static COVERAGE: Coverage = Coverage::new();
    check(
        10_000,
        (|case: Case| soundness(&case.pattern(), &case.texts(), &COVERAGE))
            as fn(Case) -> TestResult,
    );
    COVERAGE.assert_at_least(85, 30);
}

#[test]
fn repeating_a_pattern_stays_sound() {
    static COVERAGE: Coverage = Coverage::new();
    fn property(case: Case, copies: u8) -> TestResult {
        let Some(text) = case.derived() else {
            return TestResult::discard();
        };
        let copies = 1 + copies as usize % 6;
        let pattern = format!("(?:{}){{{copies}}}", case.pattern());
        let text = text.repeat(copies);
        soundness(
            &pattern,
            &[format!("{}{text}{}", case.before, case.after), text],
            &COVERAGE,
        )
    }
    check(2000, property as fn(Case, u8) -> TestResult);
    COVERAGE.assert_at_least(80, 40);
}

#[test]
fn a_group_does_not_change_the_plan() {
    fn property(case: Case) -> TestResult {
        let pattern = case.pattern();
        if Regex::new(&pattern).is_err() {
            return TestResult::discard();
        }
        let plan = plan_pattern(&pattern);
        TestResult::from_bool(
            plan_pattern(&format!("({pattern}\n)")) == plan_pattern(&format!("(?:{pattern}\n)"))
                && plan_pattern(&format!("({pattern})")) == plan,
        )
    }
    check(1000, property as fn(Case) -> TestResult);
}

#[test]
fn a_literal_requires_exactly_its_trigrams() {
    fn property(literal: Vec<u8>, any: String) -> bool {
        let literal = literal
            .iter()
            .map(|&byte| CHARS[byte as usize % CHARS.len()])
            .chain(any.chars())
            .collect::<Vec<_>>();
        let mut trigrams = literal
            .windows(3)
            .map(|window| Trigram([window[0], window[1], window[2]]))
            .collect::<Vec<_>>();
        trigrams.sort();
        trigrams.dedup();
        let expected = if trigrams.is_empty() {
            Plan::All
        } else {
            Plan::And(trigrams)
        };
        plan_pattern(&regex::escape(&literal.iter().collect::<String>())) == expected
    }
    check(1000, property as fn(Vec<u8>, String) -> bool);
}

#[derive(Debug, Clone)]
struct ShapeCase {
    shape: Shape,
    choices: Vec<u8>,
}

fn random_shape(g: &mut Gen, depth: usize) -> Shape {
    let literal = |g: &mut Gen, max: usize| {
        Shape::Literal((0..below(g, max + 1)).map(|_| letter(g)).collect())
    };
    if depth == 0 {
        return match below(g, 12) {
            0 => Shape::Opaque,
            1 => literal(g, 70),
            _ => literal(g, 4),
        };
    }
    match below(g, 10) {
        0..=4 => Shape::Concat(
            (0..below(g, 5))
                .map(|_| random_shape(g, depth - 1))
                .collect(),
        ),
        5 | 6 => Shape::Alternate(
            (0..below(g, 4))
                .map(|_| random_shape(g, depth - 1))
                .collect(),
        ),
        7 => Shape::Alternate((0..below(g, 24)).map(|_| literal(g, 4)).collect()),
        _ => Shape::AtLeastOnce(Box::new(random_shape(g, depth - 1))),
    }
}

fn derive_from_shape(shape: &Shape, choices: &mut Choices, out: &mut String) -> Option<()> {
    match shape {
        Shape::Opaque => {
            for _ in 0..choices.below(4) {
                out.push(choices.pick(CHARS)?);
            }
        }
        Shape::Literal(chars) => out.extend(chars),
        Shape::Concat(parts) => {
            for part in parts {
                derive_from_shape(part, choices, out)?;
            }
        }
        Shape::Alternate(branches) => {
            if branches.is_empty() {
                return None;
            }
            derive_from_shape(&branches[choices.below(branches.len())], choices, out)?;
        }
        Shape::AtLeastOnce(body) => {
            for _ in 0..1 + choices.below(4) {
                derive_from_shape(body, choices, out)?;
            }
        }
    }
    Some(())
}

fn shrunk_shape(shape: &Shape) -> Vec<Shape> {
    let list = |parts: &Vec<Shape>, build: fn(Vec<Shape>) -> Shape| {
        let mut out = parts.clone();
        out.extend(without_each(parts).map(build));
        for (i, part) in parts.iter().enumerate() {
            out.extend(shrunk_shape(part).into_iter().map(|part| {
                let mut parts = parts.clone();
                parts[i] = part;
                build(parts)
            }));
        }
        out
    };
    match shape {
        Shape::Opaque => vec![Shape::Literal(Vec::new())],
        Shape::Literal(chars) => without_each(chars).map(Shape::Literal).collect(),
        Shape::Concat(parts) => list(parts, Shape::Concat),
        Shape::Alternate(branches) => list(branches, Shape::Alternate),
        Shape::AtLeastOnce(body) => {
            let mut out = vec![(**body).clone()];
            out.extend(
                shrunk_shape(body)
                    .into_iter()
                    .map(|body| Shape::AtLeastOnce(Box::new(body))),
            );
            out
        }
    }
}

impl Arbitrary for ShapeCase {
    fn arbitrary(g: &mut Gen) -> Self {
        let depth = below(g, 5);
        Self {
            shape: random_shape(g, depth),
            choices: (0..1 + below(g, 24)).map(|_| u8::arbitrary(g)).collect(),
        }
    }

    fn shrink(&self) -> Box<dyn Iterator<Item = Self>> {
        let (shape, choices) = (self.shape.clone(), self.choices.clone());
        Box::new(
            shrunk_shape(&self.shape)
                .into_iter()
                .map(move |shape| Self {
                    shape,
                    choices: choices.clone(),
                })
                .chain(self.choices.shrink().map(move |choices| Self {
                    shape: shape.clone(),
                    choices,
                })),
        )
    }
}

#[test]
fn a_document_containing_a_text_of_a_shape_is_admitted() {
    static COVERAGE: Coverage = Coverage::new();
    fn property(case: ShapeCase, before: String, after: String) -> TestResult {
        let mut text = String::new();
        let mut choices = Choices {
            bytes: &case.choices,
            next: 0,
        };
        if derive_from_shape(&case.shape, &mut choices, &mut text).is_none() {
            return TestResult::discard();
        }
        let plan = plan(&case.shape);
        COVERAGE.cases.fetch_add(1, Relaxed);
        COVERAGE.matched.fetch_add(1, Relaxed);
        COVERAGE
            .selective
            .fetch_add(is_selective(&plan).into(), Relaxed);
        for text in [format!("{before}{text}{after}"), text] {
            if !plan_admits(&plan, &text) {
                return TestResult::error(format!("{plan:?} dropped {text:?}"));
            }
        }
        TestResult::passed()
    }
    check(
        10_000,
        property as fn(ShapeCase, String, String) -> TestResult,
    );
    COVERAGE.assert_at_least(100, 25);
}
