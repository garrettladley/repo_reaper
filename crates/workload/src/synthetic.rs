//! Random-access code-search cases. A case depends only on its seed, numeric
//! ID and byte budget. No fixture paths, wall clock or ambient RNG are used.
//! Increase the budget at the same ID to stress the same query family.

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

pub const MIN_BYTES: usize = 512;
pub const MAX_BYTES: usize = 8 << 20;
pub const MAX_QUERY_BYTES: usize = 1 << 16;

macro_rules! families {
    ($($variant:ident => $name:literal),+ $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        enum Kind { $($variant),+ }
        const FAMILIES: &[Kind] = &[$(Kind::$variant),+];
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

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct File {
    /// A relative, unique, slash-separated path within the case.
    pub path: String,
    pub content: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Case {
    pub seed: u64,
    pub id: u64,
    pub kind: &'static str,
    /// Language of the first file. Distractors may use other languages.
    pub language: &'static str,
    pub files: Vec<File>,
    /// A nonempty, case-sensitive string with an independent direct oracle.
    pub literal: String,
    /// Match this against each complete file. Its matches may differ from the literal.
    pub regex: String,
    /// The ranked probe may be a path, prose, a trace, identifiers or a phrase.
    pub query: String,
    /// Ascending file indices with a literal occurrence, independent of ranking.
    pub targets: Vec<usize>,
}

impl Case {
    pub fn bytes(&self) -> usize {
        self.files.iter().map(|file| file.content.len()).sum()
    }

    /// (File index, byte start) for each non-overlapping literal match in file order.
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

/// Every consecutive family cycle covers every family, and similarly for
/// languages. The coprime lengths give all pairs before repeating. The
/// remaining choices still change on subsequent cycles.
///
/// # Panics
///
/// The total UTF-8 source budget must be in [MIN_BYTES, MAX_BYTES].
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
