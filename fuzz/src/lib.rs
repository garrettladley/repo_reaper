//! The soundness check shared by the fuzz targets.

pub mod pattern;

use regex::{Regex, RegexBuilder};
use regex_syntax::hir::{Class, Hir, HirKind};
use repo_reaper_regex_plan::{Plan, plan_admits, plan_with_literal};

const MAX_PATTERN_LEN: usize = 2048;
const MAX_WITNESS_LEN: usize = 4096;

/// Panics if the plan for `pattern` rejects a text it matches.
pub fn check(pattern: &str, text: &str, choices: &[u8]) {
    if pattern.len() > MAX_PATTERN_LEN {
        return;
    }
    let (plan, required) = plan_with_literal(pattern);
    let Ok(regex) = RegexBuilder::new(pattern)
        .size_limit(1 << 20)
        .dfa_size_limit(1 << 20)
        .build()
    else {
        return;
    };

    check_text(pattern, &regex, &plan, &required, text);
    check_text(pattern, &regex, &plan, &required, pattern);

    let letters = pattern
        .chars()
        .filter(|char_| char_.is_alphanumeric())
        .collect::<String>();
    check_text(pattern, &regex, &plan, &required, &letters.to_uppercase());
    check_text(pattern, &regex, &plan, &required, &letters.to_lowercase());
    check_text(pattern, &regex, &plan, &required, &letters);

    let Ok(hir) = regex_syntax::parse(pattern) else {
        return;
    };
    for offset in 0..4 {
        let mut choices = Choices {
            bytes: choices,
            next: offset,
        };
        let mut witness = String::new();
        if derive(&hir, &mut choices, &mut witness).is_some() {
            check_text(pattern, &regex, &plan, &required, &witness);
            check_text(
                pattern,
                &regex,
                &plan,
                &required,
                &format!("{text}{witness}{text}"),
            );
        }
    }
}

fn check_text(pattern: &str, regex: &Regex, plan: &Plan, required: &str, text: &str) {
    if regex.is_match(text) {
        assert!(
            text.contains(required),
            "{pattern:?} did not require {required:?}"
        );
        assert!(
            plan_admits(plan, text),
            "{pattern:?} matches {text:?}, which its plan rejects: {plan:?}"
        );
    }
}

struct Choices<'a> {
    bytes: &'a [u8],
    next: usize,
}

impl Choices<'_> {
    fn below(&mut self, bound: usize) -> usize {
        self.next += 1;
        match self.bytes.get(self.next % self.bytes.len().max(1)) {
            Some(&byte) => byte as usize % bound,
            None => 0,
        }
    }
}

/// Appends a text the expression should match, ignoring look-around.
fn derive(hir: &Hir, choices: &mut Choices, out: &mut String) -> Option<()> {
    if out.len() > MAX_WITNESS_LEN {
        return None;
    }
    match hir.kind() {
        HirKind::Empty | HirKind::Look(_) => {}
        HirKind::Literal(literal) => out.push_str(std::str::from_utf8(&literal.0).ok()?),
        HirKind::Class(class) => {
            let class = match class {
                Class::Unicode(class) => class.clone(),
                Class::Bytes(class) => class.to_unicode_class()?,
            };
            if class.ranges().is_empty() {
                return None;
            }
            let range = class.ranges()[choices.below(class.ranges().len())];
            let char_ = range.start() as u32 + choices.below(range.len().min(256)) as u32;
            out.push(char::from_u32(char_).unwrap_or(range.start()));
        }
        HirKind::Repetition(repetition) => {
            let spare = repetition.max.map_or(3, |max| max - repetition.min);
            for _ in 0..repetition.min as usize + choices.below(spare.min(3) as usize + 1) {
                let before = out.len();
                derive(&repetition.sub, choices, out)?;
                if out.len() == before {
                    break;
                }
            }
        }
        HirKind::Capture(capture) => derive(&capture.sub, choices, out)?,
        HirKind::Concat(parts) => {
            for part in parts {
                derive(part, choices, out)?;
            }
        }
        HirKind::Alternation(branches) => {
            derive(&branches[choices.below(branches.len())], choices, out)?;
        }
    }
    Some(())
}
