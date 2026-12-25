//! Seeded source trees for benchmarks. No search or tokenizer dependencies.
//!
//! [`generate`] writes a tree of small files to disk with labelled queries.
//! [`synthetic`] builds adversarial search cases and issue-localization tasks
//! in memory, each to an exact byte budget. The same arguments give the same
//! output on every platform.
//!
//! ```
//! use repo_reaper_workload::{SCALES, SEED, generate};
//!
//! let tmp = tempfile::tempdir()?;
//! let (name, files) = SCALES[0];
//! let fixture = generate(&tmp.path().join(name), files, SEED)?;
//!
//! assert_eq!((name, files), ("micro", 16));
//! assert_eq!(fixture.examples.len(), 16);
//! # Ok::<(), std::io::Error>(())
//! ```

use std::{fmt::Write, fs, io, path::Path};

use repo_reaper_one_indexed::OneIndexed;
use serde_json::{Value, json};

pub mod synthetic;

/// Default seed for the benchmarks and the command-line tool.
pub const SEED: u64 = 0x5eed_cafe;
/// Named tree sizes as (name, file count) pairs, smallest first.
pub const SCALES: [(&str, usize); 5] = [
    ("micro", 16),
    ("small", 128),
    ("medium", 1_024),
    ("large", 4_096),
    ("xl", 16_384),
];
const VERBS: [&str; 16] = [
    "validate",
    "parse",
    "merge",
    "compute",
    "delete",
    "serialize",
    "archive",
    "publish",
    "restore",
    "resolve",
    "schedule",
    "create",
    "filter",
    "update",
    "refresh",
    "format",
];
const OBJECTS: [&str; 16] = [
    "invoice",
    "session",
    "message",
    "payment",
    "customer",
    "report",
    "cache",
    "document",
    "profile",
    "attachment",
    "record",
    "event",
    "product",
    "route",
    "worker",
    "order",
];
const DOMAINS: [&str; 16] = [
    "mobile",
    "billing",
    "support",
    "search",
    "analytics",
    "shipping",
    "catalog",
    "retry",
    "gateway",
    "storage",
    "delivery",
    "email",
    "backup",
    "web",
    "audit",
    "account",
];

// A fixed algorithm and integer widths keep fixtures stable across platforms.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 32) as usize
    }
}

// Each template receives a declaration name and a short string literal.
const TEMPLATES: &[(&str, &str)] = &[
    ("rs", "pub fn NAME() -> &'static str { \"TEXT\" }"),
    ("py", "def NAME(): return \"TEXT\""),
    ("js", "export function NAME() { return \"TEXT\"; }"),
    ("ts", "export function NAME(): string { return \"TEXT\"; }"),
    ("go", "func NAME() string { return \"TEXT\" }"),
    ("rb", "def NAME; \"TEXT\"; end"),
    ("java", "static String NAME() { return \"TEXT\"; }"),
    ("kt", "fun NAME() = \"TEXT\""),
    ("cpp", "const char* NAME() { return \"TEXT\"; }"),
    ("swift", "func NAME() -> String { return \"TEXT\" }"),
    ("lua", "function NAME() return \"TEXT\" end"),
    ("ex", "def NAME(), do: \"TEXT\""),
    ("md", "## NAME\n\nTEXT\n"),
    ("toml", "NAME = \"TEXT\""),
    ("sql", "SELECT 'TEXT' AS NAME;"),
    ("sh", "NAME() { echo 'TEXT'; }"),
];

/// Size and labels of a tree written by [`generate`].
///
/// ```
/// use repo_reaper_workload::{SEED, generate};
///
/// let tmp = tempfile::tempdir()?;
/// let root = tmp.path().join("tree");
/// let fixture = generate(&root, 1, SEED)?;
///
/// let expected = &fixture.examples[0]["results"][0];
/// let source = std::fs::read_to_string(root.join(expected["path"].as_str().unwrap()))?;
/// assert_eq!(fixture.bytes, source.len() as u64);
/// assert!(source.contains(expected["content"].as_str().unwrap()));
/// # Ok::<(), std::io::Error>(())
/// ```
pub struct Fixture {
    /// Total size of the source files, excluding directory overhead.
    pub bytes: u64,
    /// Labelled queries as JSON objects with `query`, `query_shape`, `narrative`
    /// and `results`. Result paths are relative to the tree root and use `/`.
    /// Evidence line numbers are 1-based and inclusive.
    pub examples: Vec<Value>,
}

/// Writes `count` source files under `root` and returns their size and labels.
///
/// Files cycle through 16 formats, each holding 3 to 17 short declarations. The
/// first 64 files get one query each, so there are `count.min(64)` examples in
/// file order. Query shapes alternate between `identifier`, `path`,
/// `conceptual` and `error_message`.
///
/// # Errors
///
/// `root` must not exist and its parent must. Any other filesystem error is
/// also returned, and files already written are left in place.
///
/// ```
/// use repo_reaper_workload::{SEED, generate};
///
/// let tmp = tempfile::tempdir()?;
/// let first = generate(&tmp.path().join("first"), 4, SEED)?;
/// let second = generate(&tmp.path().join("second"), 4, SEED)?;
/// assert_eq!(first.examples, second.examples);
///
/// let shapes: Vec<_> = first.examples.iter().map(|e| &e["query_shape"]).collect();
/// assert_eq!(shapes, ["identifier", "path", "conceptual", "error_message"]);
///
/// let again = generate(&tmp.path().join("first"), 4, SEED);
/// assert_eq!(again.err().unwrap().kind(), std::io::ErrorKind::AlreadyExists);
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn generate(root: &Path, count: usize, seed: u64) -> io::Result<Fixture> {
    fs::create_dir(root)?;
    let mut rng = Rng(seed);
    let mut examples = Vec::new();
    let mut bytes = 0;
    let offset = rng.next() % 4096;
    for id in 0..count {
        let (ext, template) = TEMPLATES[(id + offset) % TEMPLATES.len()];
        // Odd stride permutes the 4096 possible triples before repeating.
        let key = (id * 1597 + offset) % 4096;
        let (verb, object, domain) = (VERBS[key % 16], OBJECTS[key / 16 % 16], DOMAINS[key / 256]);
        let symbol = if id < 4096 {
            format!("{verb}_{domain}_{object}_{id}")
        } else {
            format!("{verb}_{object}_{id}")
        };
        let dir = format!("{domain}/part_{:02}", id / 128);
        let relative = format!("{dir}/{object}_{id}.{ext}");
        let mut source = match ext {
            "go" => "package service\n".to_owned(),
            "java" => format!("class Service{id} {{\n"),
            "ex" => format!("defmodule Service{id} do\n"),
            _ => String::new(),
        };
        let lines = 3 + rng.next() % 15;
        let target = rng.next() % lines;
        for line in 0..lines {
            let name = if line == target {
                symbol.clone()
            } else {
                format!(
                    "{}_{}_{}",
                    VERBS[rng.next() % 16],
                    OBJECTS[rng.next() % 16],
                    line
                )
            };
            let message = format!(
                "{} {} status {} for job {id}",
                DOMAINS[rng.next() % 16],
                OBJECTS[rng.next() % 16],
                rng.next() % 128
            );
            // Only sample unique task triples. The rest of the tree supplies distractors.
            let start = (line == target && id < 64)
                .then(|| OneIndexed::from_zero_indexed(source.lines().count()));
            let body = template.replace("NAME", &name).replace("TEXT", &message);
            writeln!(source, "{body}").unwrap();
            if let Some(start) = start {
                let end = start
                    .checked_add(body.matches('\n').count())
                    .expect("declaration fits in the source");
                let (query_shape, query) = match (id + id / TEMPLATES.len()) % 4 {
                    0 => ("identifier", format!("where is {symbol} defined")),
                    1 => ("path", relative.clone()),
                    2 => (
                        "conceptual",
                        format!("how do we {verb} the {object} in {domain}"),
                    ),
                    _ => ("error_message", format!("\"{message}\"")),
                };
                examples.push(json!({
                    "query": query, "query_shape": query_shape, "narrative": "Find the generated declaration",
                    "results": [{"path": relative, "content": body, "relevant": true, "rank": 1,
                                 "evidence": [{"start_line":start, "end_line":end,
                                               "snippet":body}]}]
                }));
            }
        }
        match ext {
            "java" => source.push_str("}\n"),
            "ex" => source.push_str("end\n"),
            _ => {}
        }
        fs::create_dir_all(root.join(dir))?;
        bytes += source.len() as u64;
        fs::write(root.join(relative), source)?;
    }
    Ok(Fixture { bytes, examples })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reproducible_and_labels_are_real_source_ranges() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("original");
        let copy = tmp.path().join("copy");
        let a = generate(&root, 64, SEED).unwrap();
        let b = generate(&copy, 64, SEED).unwrap();
        let other = generate(&tmp.path().join("other"), 64, SEED + 1).unwrap();
        assert_eq!(a.examples, b.examples);
        assert_ne!(a.examples, other.examples);
        assert_eq!(a.examples.len(), 64);
        assert!(generate(&root, 1, SEED).is_err());
        let mut total = 0;
        for query in &a.examples {
            let result = &query["results"][0];
            let path = result["path"].as_str().unwrap();
            let source = fs::read_to_string(root.join(path)).unwrap();
            assert_eq!(source, fs::read_to_string(copy.join(path)).unwrap());
            total += source.len() as u64;
            let span = &result["evidence"][0];
            let start = span["start_line"].as_u64().unwrap() as usize;
            let end = span["end_line"].as_u64().unwrap() as usize;
            let snippet = source
                .lines()
                .skip(start - 1)
                .take(end - start + 1)
                .collect::<Vec<_>>()
                .join("\n");
            assert_eq!(snippet, span["snippet"]);
        }
        assert_eq!(total, a.bytes);
    }
}
