use std::fmt::Write;

use repo_reaper_one_indexed::OneIndexed;

use super::{DOMAINS, Kind, MAX_QUERY_BYTES, OBJECTS, Recipe, Stream, VERBS};

fn title(word: &str) -> String {
    let mut text = word.to_owned();
    text[..1].make_ascii_uppercase();
    text
}

pub(super) fn identifier(rng: &mut Stream) -> String {
    let verb = rng.pick(&VERBS);
    let domain = rng.pick(&DOMAINS);
    let object = rng.pick(&OBJECTS);
    let suffix = rng.next() as u32;
    match rng.index(5) {
        0 => format!("{verb}{}{}V{suffix:08x}", title(domain), title(object)),
        1 => format!("{}HTTP2{}_{suffix:08x}", title(verb), title(object)),
        2 => format!("{domain}_{object}_{suffix:08x}").to_ascii_uppercase(),
        3 => format!("{}V2{suffix:08x}", title(object)),
        _ => format!("{verb}_{domain}_{object}_{suffix:08x}"),
    }
}

pub(super) fn literal(kind: Kind, rng: &mut Stream, symbol: &str, budget: usize) -> String {
    match kind {
        Kind::Short => rng
            .pick(&["id", "fn", "go", "42", "_x", "p0", "IO", "db"])
            .to_owned(),
        Kind::Phrase | Kind::Phrases => format!(
            "{} {} {}",
            rng.pick(&VERBS),
            rng.pick(&DOMAINS),
            rng.pick(&OBJECTS)
        ),
        Kind::Unicode | Kind::Boundary => {
            let word = rng.pick(&[
                "設定",
                "Δοκιμή",
                "é",
                "e\u{301}",
                "🚦",
                "हिन्दी",
                "رسالة",
                "ß",
                "İ",
                "🧑‍💻",
            ]);
            format!("{word}{symbol}")
        }
        Kind::Multiline => format!("{}:{}\n  {symbol}", rng.pick(&DOMAINS), rng.pick(&OBJECTS)),
        Kind::Punctuation => format!(
            "{}[{}].{}(a+b)?",
            rng.pick(&OBJECTS),
            rng.index(4096),
            rng.pick(&VERBS)
        ),
        Kind::Dense => rng
            .pick(&["a", "i", "io", "____", "λλ", "0", "node"])
            .to_owned(),
        Kind::Literal => {
            let len = (budget / 4).min(MAX_QUERY_BYTES);
            const ALPHABET: &[u8] =
                b"abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_";
            (0..len).map(|_| char::from(rng.pick(ALPHABET))).collect()
        }
        _ => symbol.to_owned(),
    }
}

fn escape(literal: &str) -> String {
    let mut text = String::with_capacity(literal.len());
    for ch in literal.chars() {
        if r"\.+*?()|[]{}^$".contains(ch) {
            text.push('\\');
        }
        text.push(ch);
    }
    text
}

impl Recipe {
    pub(super) fn probes(&self, path: &str, budget: usize) -> (String, String) {
        let mut rng = self.stream(0);
        let literal = &self.literal;
        let escaped = escape(literal);
        let pattern = match self.kind {
            Kind::Short => format!(r"\b{escaped}\b"),
            Kind::Multiline => escaped.replace('\n', r"\r?\n"),
            Kind::Alternatives => format!("(?:{}|{}|{})", self.near, rng.pick(&OBJECTS), escaped),
            Kind::Phrase if rng.index(2) == 0 => escaped.replace(' ', r"[ \t]+"),
            Kind::Symbol => match rng.index(4) {
                0 => format!("(?i:{escaped})"),
                1 => format!("(?m:^.*?{escaped}.*$)"),
                2 => format!("(?P<name>{escaped})(?:[.(])?"),
                _ => escaped,
            },
            _ => escaped,
        };
        let limit = (budget / 2).min(MAX_QUERY_BYTES);
        let query = match self.kind {
            Kind::Path => {
                let line = OneIndexed::from_zero_indexed(rng.index(512));
                let column = OneIndexed::from_zero_indexed(rng.index(96));
                format!("{path}:{line}:{column}")
            }
            Kind::Phrase | Kind::Multiline | Kind::Unicode => format!("\"{literal}\""),
            Kind::Phrases => {
                let mut text = String::with_capacity(limit);
                while text.len() + literal.len() + 3 <= limit {
                    write!(&mut text, "\"{literal}\" ").unwrap();
                }
                text
            }
            Kind::Trace | Kind::Identifier => {
                let mut text = String::with_capacity(limit);
                writeln!(&mut text, "Failed to {} {literal}", rng.pick(&VERBS)).unwrap();
                let chunk = if self.kind == Kind::Trace {
                    text.push_str("{\"traceId\":\"");
                    rng.pick(&["a1b2c3d4", "f00d0fac", "Z2x0Y9z9"])
                } else {
                    rng.pick(&["HTTP2Reader_", "a1b2", "retryQueueId", "get_v4_id_"])
                };
                let end = if self.kind == Kind::Trace { "\"}" } else { "" };
                while text.len() + chunk.len() + end.len() <= limit {
                    text.push_str(chunk);
                }
                text.push_str(end);
                text
            }
            Kind::Skew | Kind::Nested => {
                let error = rng.pick(&["expected", "invalid", "unable to load", "missing"]);
                format!(
                    "{} {literal} failed\n{error} {} at {path}:{}\nexpected \x60{literal}\x60",
                    rng.pick(&VERBS),
                    rng.pick(&OBJECTS),
                    OneIndexed::from_zero_indexed(rng.index(256))
                )
            }
            _ => literal.clone(),
        };
        (query, pattern)
    }
}
