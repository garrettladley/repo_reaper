//! Random-access code-search cases. A case depends only on its seed, numeric
//! ID and byte budget. No fixture paths, wall clock or ambient RNG are used.
//! Increase the budget at the same ID to stress the same query family.
//!
//! [`generate`] makes single searches with an exact-match oracle. [`agent_task`]
//! makes a bug report, a replay of searches and the lines that need a fix.
//!
//! ```
//! use repo_reaper_workload::synthetic::{MIN_BYTES, generate};
//!
//! let small = generate(7, 3, MIN_BYTES);
//! let large = generate(7, 3, 4 * MIN_BYTES);
//!
//! assert_eq!((small.kind, small.language), (large.kind, large.language));
//! assert_eq!((small.bytes(), large.bytes()), (512, 2048));
//! ```

pub use agent::{AgentTask, FixSpan, Step, TASK_KINDS, agent_task};
use serde::{Deserialize, Serialize};
pub use syntax::LANGUAGES;
use syntax::{SYNTAX, Syntax};

use super::{DOMAINS, OBJECTS, VERBS};

mod agent;
mod probes;
mod source;
mod sql;
mod syntax;
#[cfg(test)]
mod tests;

/// Smallest accepted source budget, in bytes.
pub const MIN_BYTES: usize = 512;
/// Largest accepted source budget, in bytes (8 MiB).
pub const MAX_BYTES: usize = 8 << 20;
/// Upper bound on the byte length of each generated query, literal and regex.
pub const MAX_QUERY_BYTES: usize = 1 << 16;

macro_rules! families {
    ($($variant:ident => $name:literal),+ $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        enum Kind { $($variant),+ }
        const FAMILIES: &[Kind] = &[$(Kind::$variant),+];
        /// Query families that [`generate`] cycles through, as used in [`Case::kind`].
        pub const KINDS: &[&str] = &[$($name),+];
    }
}

families! {
    Symbol => "symbol",
    Missing => "missing",
    Short => "short",
    Phrase => "phrase",
    Unicode => "unicode",
    Multiline => "multiline",
    Boundary => "boundary",
    Punctuation => "punctuation",
    Dense => "dense",
    Comments => "comments",
    Identifier => "long-identifier",
    Phrases => "many-phrases",
    Trace => "trace",
    Nested => "nested",
    Fanout => "fanout",
    Skew => "skew",
    Path => "path",
    Literal => "long-literal",
    Alternatives => "alternation",
}

/// One in-memory source file. Nothing is written to disk.
///
/// ```
/// use repo_reaper_workload::synthetic::File;
///
/// let file: File = serde_json::from_str(r#"{"path":"src/a.rs","content":"fn a() {}"}"#)?;
/// assert_eq!(file.path, "src/a.rs");
/// assert_eq!(file.content, "fn a() {}");
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct File {
    /// A relative, unique, slash-separated path within the case.
    pub path: String,
    /// UTF-8 source, never empty. It may end mid-statement.
    pub content: String,
}

/// Source files with one search to run over them, in three forms.
///
/// ```
/// use repo_reaper_workload::synthetic::{KINDS, MIN_BYTES, generate};
///
/// let case = (0..KINDS.len() as u64)
///     .map(|id| generate(0, id, MIN_BYTES))
///     .find(|case| case.kind == "phrase")
///     .unwrap();
///
/// assert_eq!(case.query, format!("\"{}\"", case.literal));
/// assert_eq!(case.targets, [0]);
/// assert!(case.files[0].content.contains(&case.literal));
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Case {
    /// The seed passed to [`generate`].
    pub seed: u64,
    /// The case ID passed to [`generate`].
    pub id: u64,
    /// Query family, one of [`KINDS`].
    pub kind: &'static str,
    /// Language of the first file. Distractors may use other languages.
    pub language: &'static str,
    /// Source files whose contents add up to the exact byte budget.
    pub files: Vec<File>,
    /// A nonempty, case-sensitive string with an independent direct oracle.
    pub literal: String,
    /// Match this against each complete file. Its matches may differ from the literal.
    pub regex: String,
    /// The ranked probe may be a path, prose, a trace, identifiers or a phrase.
    pub query: String,
    /// Ascending file indices with a literal occurrence, independent of ranking.
    /// Empty only for the `missing` kind.
    pub targets: Vec<usize>,
}

impl Case {
    /// Returns the total UTF-8 length of the file contents, excluding paths.
    ///
    /// ```
    /// use repo_reaper_workload::synthetic::generate;
    ///
    /// assert_eq!(generate(0, 0, 600).bytes(), 600);
    /// ```
    pub fn bytes(&self) -> usize {
        self.files.iter().map(|file| file.content.len()).sum()
    }

    /// (File index, byte start) for each non-overlapping literal match in file order.
    ///
    /// Offsets are 0-based within each file. Only files in [`Case::targets`] are
    /// searched.
    ///
    /// # Panics
    ///
    /// The iterator panics if a target is not a valid index into [`Case::files`].
    ///
    /// ```
    /// use repo_reaper_workload::synthetic::{File, MIN_BYTES, generate};
    ///
    /// let mut case = generate(0, 0, MIN_BYTES);
    /// case.literal = "aa".into();
    /// case.files = vec![
    ///     File { path: "a.txt".into(), content: "none".into() },
    ///     File { path: "b.txt".into(), content: "aaaa baa".into() },
    /// ];
    /// case.targets = vec![1];
    ///
    /// assert_eq!(case.hits().collect::<Vec<_>>(), [(1, 0), (1, 2), (1, 6)]);
    /// ```
    pub fn hits(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.targets.iter().flat_map(|&index| {
            self.files[index]
                .content
                .match_indices(&self.literal)
                .map(move |(at, _)| (index, at))
        })
    }
}

// SplitMix64 with separate streams for scheduling, probes and individual files.
// Draws use fixed-width arithmetic so byte lengths are host independent.
struct Stream(u64);

impl Stream {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let x = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    fn index(&mut self, len: usize) -> usize {
        ((u128::from(self.next()) * len as u128) >> 64) as usize
    }

    fn pick<T: Copy>(&mut self, values: &[T]) -> T {
        values[self.index(values.len())]
    }
}

struct Recipe {
    kind: Kind,
    syntax: &'static Syntax,
    root: u64,
    symbol: String,
    near: String,
    literal: String,
}

impl Recipe {
    fn stream(&self, slot: u64) -> Stream {
        Stream(self.root ^ Stream(slot).next())
    }
}

fn schedule(seed: u64, case_id: u64, families: usize) -> (usize, usize) {
    let mut schedule = Stream(seed);
    let mut rotate = |n| (schedule.index(n) + (case_id % n as u64) as usize) % n;
    (rotate(families), rotate(LANGUAGES.len()))
}

/// Builds the search case for a seed and ID, with exactly `budget` bytes of source.
///
/// Every consecutive family cycle covers every family, and similarly for
/// languages. The coprime lengths give all pairs before repeating. The
/// remaining choices still change on subsequent cycles.
///
/// # Panics
///
/// The total UTF-8 source budget must be in [MIN_BYTES, MAX_BYTES].
///
/// ```
/// use std::collections::HashSet;
///
/// use repo_reaper_workload::synthetic::{KINDS, MIN_BYTES, generate};
///
/// let cases: Vec<_> = (0..KINDS.len() as u64)
///     .map(|id| generate(42, id, MIN_BYTES))
///     .collect();
/// let kinds: HashSet<_> = cases.iter().map(|case| case.kind).collect();
///
/// assert_eq!(kinds.len(), KINDS.len());
/// assert_eq!(cases[5], generate(42, 5, MIN_BYTES));
/// ```
pub fn generate(seed: u64, case_id: u64, budget: usize) -> Case {
    assert!((MIN_BYTES..=MAX_BYTES).contains(&budget));
    let (family, language) = schedule(seed, case_id, KINDS.len());
    let root = Stream(seed ^ Stream(case_id).next()).next();
    let mut rng = Stream(root);
    let kind = FAMILIES[family];
    let mut symbol = probes::identifier(&mut rng);
    let mut near = symbol.clone();
    near.pop();
    near.push(if symbol.ends_with('0') { '1' } else { '0' });
    let literal = probes::literal(kind, &mut rng, &symbol, budget);
    if kind == Kind::Missing {
        symbol.clone_from(&near);
    }
    let recipe = Recipe {
        kind,
        syntax: &SYNTAX[language],
        root,
        symbol,
        near,
        literal,
    };
    let files = recipe.files(budget);
    let targets = files
        .iter()
        .enumerate()
        .filter_map(|(i, file)| file.content.contains(&recipe.literal).then_some(i))
        .collect();
    let (query, regex) = recipe.probes(&files[0].path, budget);
    Case {
        seed,
        id: case_id,
        kind: KINDS[family],
        language: LANGUAGES[language],
        files,
        literal: recipe.literal,
        query,
        regex,
        targets,
    }
}
