use std::fmt::Write;

use super::{DOMAINS, File, Kind, OBJECTS, Recipe, SYNTAX, Stream, Syntax, VERBS};

const DIRS: &[&str] = &[
    "lib",
    "src/core",
    "pkg",
    "services",
    "public/assets",
    "src/shared",
    "db/migrations",
    "tools/build",
    "src/設定",
    "examples/demo app",
    "test/data",
    "docs",
];

fn fill_repeated(out: &mut String, end: usize, token: &str) {
    let start = out.len();
    if start >= end {
        return;
    }
    out.push_str(token);
    while out.len() < end {
        let n = out.len() - start;
        let extra = (end - out.len()).min(n);
        let until = out.floor_char_boundary(start + extra);
        if until == start {
            break;
        }
        out.extend_from_within(start..until);
    }
}

pub(super) fn pad(out: &mut String, end: usize) {
    out.truncate(out.floor_char_boundary(end.min(out.len())));
    while out.len() < end {
        out.push(' ');
    }
}

pub(super) fn background(
    out: &mut String,
    end: usize,
    syntax: &Syntax,
    rng: &mut Stream,
    newline: &str,
) {
    fill(out, end, syntax, rng, newline, true);
}

fn fill(
    out: &mut String,
    end: usize,
    syntax: &Syntax,
    rng: &mut Stream,
    newline: &str,
    varied: bool,
) {
    if out.len() >= end {
        return;
    }
    let mut name = String::with_capacity(48);
    let mut message = String::with_capacity(64);
    while out.len() < end {
        name.clear();
        message.clear();
        let object = rng.pick(&OBJECTS);
        let verb = rng.pick(&VERBS);
        let domain = rng.pick(&DOMAINS);
        // A small shared vocabulary coexists with many rare names.
        let id = if rng.index(4) == 0 {
            rng.index(8)
        } else {
            rng.index(65_536)
        };
        write!(&mut name, "{verb}_{object}_{id}").unwrap();
        let status = rng.pick(&[
            "expired",
            "ready",
            "not found",
            "pending",
            "unknown",
            "invalid",
        ]);
        write!(&mut message, "{domain} {object} {status} {id}").unwrap();
        if varied && syntax.ext == "sql" {
            super::sql::statement(out, &name, &message, rng);
        } else {
            (syntax.emit)(out, &name, &message);
        }
        out.push_str(newline);
    }
    // The final source line can end mid-statement, never mid-scalar.
    pad(out, end);
}

impl Recipe {
    pub(super) fn files(&self, budget: usize) -> Vec<File> {
        let mut rng = self.stream(1);
        let count = match self.kind {
            Kind::Fanout => (budget / 256).min(8192),
            Kind::Comments | Kind::Literal | Kind::Trace | Kind::Identifier => 2,
            _ => (2 + rng.index(7)).min(budget / 256),
        };
        let tail = if self.kind == Kind::Skew {
            256
        } else {
            budget / count
        };
        let first = budget - (count - 1) * tail;
        (0..count)
            .map(|i| {
                let mut rng = self.stream(2 + i as u64);
                let syntax = if i == 0 {
                    self.syntax
                } else {
                    &SYNTAX[rng.index(SYNTAX.len())]
                };
                let path = format!(
                    "{}/{}/{}_{i}.{}",
                    rng.pick(DIRS),
                    rng.pick(&DOMAINS),
                    rng.pick(&OBJECTS),
                    syntax.ext
                );
                let positive = self.kind != Kind::Missing
                    && (i == 0
                        || (self.kind == Kind::Fanout && i % 3 == 0)
                        || (self.kind == Kind::Skew && i % 2 == 1));
                let width = if i == 0 { first } else { tail };
                File {
                    path,
                    content: self.file(syntax, &mut rng, width, positive),
                }
            })
            .collect()
    }

    fn file(&self, syntax: &Syntax, rng: &mut Stream, width: usize, positive: bool) -> String {
        let newline = rng.pick(&["\n", "\r\n", "\n", "\n\n", "\t"]);
        let name = if positive { &self.symbol } else { &self.near };
        let text = if positive { &self.literal } else { &self.near };
        let mut statement = String::new();
        (syntax.emit)(&mut statement, name, text);
        if statement.len() > width {
            statement.clone_from(text);
        }
        let spare = width - statement.len();
        let at = match self.kind {
            Kind::Boundary if positive => {
                // The first non-ASCII scalar must straddle a power of two.
                let inside = text.find(|c: char| !c.is_ascii()).unwrap() + 1;
                let mut before = statement.find(text).unwrap() + inside;
                if before.next_power_of_two() > spare + before {
                    statement.clone_from(text);
                    before = inside;
                }
                let max = (width - statement.len() + before).ilog2() as usize;
                let min = before.max(8).next_power_of_two().ilog2() as usize;
                let power = if rng.index(2) == 0 {
                    max
                } else {
                    min + rng.index(1 + max - min)
                };
                (1usize << power) - before
            }
            Kind::Nested => spare / 2,
            _ => match rng.index(5) {
                0 => 0,
                1 => spare,
                _ => rng.index(spare + 1),
            },
        };
        // Do not change the background frequency of short literal probes.
        let varied = self.kind != Kind::Short;
        let mut out = String::with_capacity(width + 192);
        let token = match self.kind {
            Kind::Comments => {
                Some(rng.pick(&["a/*b*/", "/* TODO */f();", "/** doc */ ", "/*x*/ /*β*/ "]))
            }
            Kind::Dense => Some(text.as_str()),
            Kind::Nested => Some(rng.pick(&["(", "[", "{", "call("])),
            _ => None,
        };
        if let Some(chunk) = token {
            fill_repeated(&mut out, at, chunk);
            pad(&mut out, at);
        } else {
            fill(&mut out, at, syntax, rng, newline, varied);
        }
        out.push_str(&statement);
        if let Some(chunk) = token {
            let suffix = match chunk {
                "[" => "]",
                "{" => "}",
                "(" | "call(" => ")",
                _ => chunk,
            };
            fill_repeated(&mut out, width, suffix);
            pad(&mut out, width);
        } else if out.len() < width {
            out.push('\n');
            fill(&mut out, width, syntax, rng, newline, varied);
        }
        out
    }
}
