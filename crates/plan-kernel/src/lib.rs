//! Trigram candidate plans from regex shapes.
//!
//! A caller translates a regex into a [`Shape`], and [`plan`] turns that into a [`Plan`]: a condition on a
//! document's trigrams that every matching document meets. An index can use it to skip documents. Those that
//! remain are only candidates, so the regex must still be run on them.
//!
//! ```
//! use repo_reaper_plan_kernel::{Plan, Shape, Trigram, plan};
//!
//! // The regex `(?s)foo.*bar`.
//! let shape = Shape::Concat(vec![
//!     Shape::Literal(vec!['f', 'o', 'o']),
//!     Shape::Opaque,
//!     Shape::Literal(vec!['b', 'a', 'r']),
//! ]);
//!
//! // "bar then foo" also meets this condition, though the regex does not match it.
//! assert_eq!(
//!     plan(&shape),
//!     Plan::And(vec![Trigram(['b', 'a', 'r']), Trigram(['f', 'o', 'o'])]),
//! );
//! ```

// `just verus proofs` enables the proof modules with `verus_only`.
#![cfg_attr(verus_only, feature(proc_macro_hygiene))]

#[cfg(verus_only)]
mod proof;
#[cfg(verus_only)]
pub mod spec;

#[cfg(verus_only)]
use proof::*;
#[cfg(verus_only)]
use spec::*;
#[cfg(verus_only)]
use trigrams::{packed, strict, window};
#[cfg(verus_only)]
use vstd::prelude::*;

/// Erases proof blocks in normal builds.
#[cfg(not(verus_only))]
macro_rules! proof {
    ($($step:tt)*) => {};
}

mod literal;
mod runs;
#[cfg(test)]
mod tests;
mod trigrams;
mod union;
pub use literal::required_literal;

/// Most strings tracked exactly, or as match edges, before giving up precision.
const MAX_STRINGS: usize = 16;
/// Longest string built by joining exact sets.
const MAX_JOINED_LEN: usize = 64;
/// Characters of a match edge that can take part in a trigram across a join.
const EDGE_LEN: usize = 2;
/// Once this many distinct windows have accumulated, stop shifting the
/// ordered vector on every insertion. Very repetitive inputs stay small.
const INSERT_LIMIT: usize = 64;

/// Three consecutive characters of a document.
///
/// The characters are Unicode scalar values, not bytes, and are compared exactly: case matters. Trigrams order
/// lexicographically by scalar value.
///
/// ```
/// use repo_reaper_plan_kernel::Trigram;
///
/// let chars: Vec<char> = "naïve".chars().collect();
/// let mut trigrams: Vec<_> = chars.windows(3).map(|w| Trigram([w[0], w[1], w[2]])).collect();
/// trigrams.sort();
///
/// assert_eq!(
///     trigrams,
///     [Trigram(['a', 'ï', 'v']), Trigram(['n', 'a', 'ï']), Trigram(['ï', 'v', 'e'])],
/// );
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Trigram(pub [char; 3]);

/// The set of texts a regex can match, over-approximated.
///
/// A shape describes the whole matched text, not the document around it. It may allow texts the regex rejects,
/// but must allow every text the regex accepts, or [`plan`] and [`required_literal`] can rule out real matches.
///
/// ```
/// use repo_reaper_plan_kernel::{Plan, Shape, Trigram, plan};
///
/// // The regex `^ca(r|t)`. The anchor matches no characters, so it becomes an empty literal.
/// let shape = Shape::Concat(vec![
///     Shape::Literal(vec![]),
///     Shape::Literal(vec!['c', 'a']),
///     Shape::Alternate(vec![Shape::Literal(vec!['r']), Shape::Literal(vec!['t'])]),
/// ]);
///
/// assert_eq!(
///     plan(&shape),
///     Plan::Or(vec![
///         Plan::And(vec![Trigram(['c', 'a', 'r'])]),
///         Plan::And(vec![Trigram(['c', 'a', 't'])]),
///     ]),
/// );
/// ```
#[cfg_attr(not(verus_only), derive(Debug, Clone, PartialEq, Eq))]
pub enum Shape {
    /// Any text at all. The safe answer for anything not modelled.
    Opaque,
    /// Exactly these characters. Empty for zero-width constructs.
    Literal(Vec<char>),
    /// Each shape in turn.
    Concat(Vec<Shape>),
    /// Any one of the shapes. No shapes means nothing matches.
    Alternate(Vec<Shape>),
    /// One or more texts of the shape, back to back.
    AtLeastOnce(Box<Shape>),
}

/// A condition on the trigrams of a document.
///
/// Trigrams may occur anywhere in the document, in any order, and may overlap.
///
/// ```
/// use repo_reaper_plan_kernel::{Plan, Shape, plan};
///
/// fn holds(plan: &Plan, doc: &str) -> bool {
///     match plan {
///         Plan::All => true,
///         Plan::And(trigrams) => trigrams.iter().all(|t| doc.contains(&String::from_iter(t.0))),
///         Plan::Or(plans) => plans.iter().any(|plan| holds(plan, doc)),
///         Plan::AllOf(plans) => plans.iter().all(|plan| holds(plan, doc)),
///     }
/// }
///
/// // The regex `foo(bar|baz)+`.
/// let literal = |text: &str| Shape::Literal(text.chars().collect());
/// let names = Shape::Alternate(vec![literal("bar"), literal("baz")]);
/// let plan = plan(&Shape::Concat(vec![literal("foo"), Shape::AtLeastOnce(Box::new(names))]));
///
/// assert!(holds(&plan, "let foobaz = 1;"));
/// assert!(!holds(&plan, "let foo = baz;")); // lacks "oob" and "oba"
/// assert!(!holds(&plan, "let foobat = 1;")); // lacks "bar" and "baz"
/// ```
#[cfg_attr(not(verus_only), derive(Debug, Clone, PartialEq, Eq))]
pub enum Plan {
    /// Every document qualifies.
    All,
    /// The document contains every trigram. [`plan`] returns them strictly ascending, so without duplicates.
    And(Vec<Trigram>),
    /// The document satisfies at least one plan. No plans means no document qualifies.
    Or(Vec<Plan>),
    /// The document satisfies every plan. No plans means every document qualifies.
    AllOf(Vec<Plan>),
}

/// What is known about every text matching a shape.
enum Summary {
    /// The text is one of these strings.
    Exact(Vec<Vec<char>>),
    /// The text starts with one of `prefixes`, ends with one of `suffixes`,
    /// and any document containing it satisfies `plan`.
    Partial {
        prefixes: Vec<Vec<char>>,
        suffixes: Vec<Vec<char>>,
        plan: Plan,
    },
}

/// Returns a plan satisfied by every document containing a match of `shape`.
///
/// The converse does not hold: a document can satisfy the plan without a match. The result is [`Plan::All`]
/// when no trigram can be required, as for a literal under three characters. Shapes with many alternatives may
/// get a weaker plan than they could, but never one that excludes a match.
///
/// Recurses once per level of nesting in `shape`.
///
/// ```
/// use repo_reaper_plan_kernel::{Plan, Shape, Trigram, plan};
///
/// let literal = |text: &str| Shape::Literal(text.chars().collect());
///
/// // Adjacent parts are joined, so trigrams that cross the boundary count too.
/// assert_eq!(
///     plan(&Shape::Concat(vec![literal("ca"), literal("rgo")])),
///     Plan::And(vec![
///         Trigram(['a', 'r', 'g']),
///         Trigram(['c', 'a', 'r']),
///         Trigram(['r', 'g', 'o']),
///     ]),
/// );
/// assert_eq!(plan(&literal("fn")), Plan::All);
///
/// // A shape that matches nothing rules out every document.
/// assert_eq!(plan(&Shape::Alternate(vec![])), Plan::Or(vec![]));
/// ```
#[cfg_attr(verus_only, verus_spec(result =>
    ensures
        ordered(result),
        forall|text: Seq<char>, doc: Seq<char>|
            #[trigger] matches(*shape, text) && #[trigger] occurs(text, doc)
                ==> holds(result, doc),
))]
pub fn plan(shape: &Shape) -> Plan {
    plan_of(summarize(shape))
}

#[cfg_attr(verus_only, verus_spec(result =>
    ensures
        ordered_summary(result),
        forall|text: Seq<char>| #[trigger] matches(*shape, text) ==> describes(result, text),
    decreases shape,
))]
fn summarize(shape: &Shape) -> Summary {
    match shape {
        Shape::Opaque => Summary::Partial {
            prefixes: unknown_edges(),
            suffixes: unknown_edges(),
            plan: Plan::All,
        },
        Shape::Literal(chars) => Summary::Exact(vec![chars.clone()]),
        Shape::Concat(parts) => {
            let mut summary = Summary::Exact(unknown_edges());
            let mut i = 0;
            #[cfg_attr(verus_only, verus_spec(
                invariant
                    i <= parts.len(),
                    ordered_summary(summary),
                    *shape matches Shape::Concat(all) && *parts == all,
                    forall|text: Seq<char>|
                        #[trigger] matches_all(parts@.take(i as int), text)
                            ==> describes(summary, text),
                decreases parts.len() - i,
            ))]
            while i < parts.len() {
                let part = summarize(&parts[i]);
                proof! {
                    last_part_splits_off(parts@.take(i + 1));
                    assert(parts@.take(i + 1).drop_last() =~= parts@.take(i as int));
                }
                summary = concat(summary, part);
                i += 1;
            }
            proof! {
                assert(parts@.take(i as int) =~= parts@);
                concat_matches_all(*shape);
            }
            summary
        }
        Shape::Alternate(branches) => {
            let mut summaries = Vec::new();
            let mut i = 0;
            #[cfg_attr(verus_only, verus_spec(
                invariant
                    i <= branches.len(),
                    *shape matches Shape::Alternate(all) && *branches == all,
                    summaries.len() == i,
                    forall|k: int| 0 <= k < i ==> ordered_summary(#[trigger] summaries[k]),
                    forall|k: int, text: Seq<char>|
                        0 <= k < i && #[trigger] matches(branches[k], text)
                            ==> describes(summaries[k], text),
                decreases branches.len() - i,
            ))]
            while i < branches.len() {
                summaries.push(summarize(&branches[i]));
                i += 1;
            }
            let summary = alternate(summaries);
            proof! {
                assert forall|text: Seq<char>| #[trigger] matches(*shape, text)
                    implies describes(summary, text) by {
                    let k = choose|k: int|
                        0 <= k < branches.len() && matches(#[trigger] branches[k], text);
                }
            }
            summary
        }
        Shape::AtLeastOnce(body) => {
            let summary = summarize(body);
            let prefixes = prefixes_of(&summary);
            let suffixes = suffixes_of(&summary);
            let plan = plan_of(summary);
            proof! {
                body_describes_repetition(*shape, prefixes@, suffixes@, plan);
            }
            Summary::Partial {
                prefixes,
                suffixes,
                plan,
            }
        }
    }
}

#[cfg_attr(verus_only, verus_spec(result =>
    requires ordered_summary(left), ordered_summary(right),
    ensures
        ordered_summary(result),
        forall|a: Seq<char>, b: Seq<char>|
            #[trigger] describes(left, a) && #[trigger] describes(right, b)
                ==> describes(result, a + b),
))]
fn concat(left: Summary, right: Summary) -> Summary {
    match (&left, &right) {
        (Summary::Exact(l), Summary::Exact(r)) if can_join(l, r) => {
            return Summary::Exact(join_all(l, r));
        }
        _ => {}
    }

    let left_suffixes = suffixes_of(&left);
    let right_prefixes = prefixes_of(&right);

    // An exact side may be shorter than an edge, so the edge of the whole can
    // extend past it into the other side.
    let prefixes = match &left {
        Summary::Exact(l) => prefixes(&join_all(l, &right_prefixes)),
        Summary::Partial { prefixes, .. } => prefixes.clone(),
    };
    let suffixes = match &right {
        Summary::Exact(r) => suffixes(&join_all(&left_suffixes, r)),
        Summary::Partial { suffixes, .. } => suffixes.clone(),
    };

    let left_plan = plan_of(left);
    let right_plan = plan_of(right);
    let boundary = if fits(left_suffixes.len(), right_prefixes.len()) {
        any_string(&join_all(&left_suffixes, &right_prefixes))
    } else {
        Plan::All
    };

    let sides = both(left_plan, right_plan);
    let plan = both(sides, boundary);

    proof! {
        assert forall|a: Seq<char>, b: Seq<char>|
            #[trigger] describes(left, a) && #[trigger] describes(right, b)
            implies describes(Summary::Partial { prefixes, suffixes, plan }, a + b) by {
            sides_occur(a, b);
            admits_part(left_plan, a, a + b);
            admits_part(right_plan, b, a + b);
            assert(admits(boundary, a + b));
        }
    }
    Summary::Partial {
        prefixes,
        suffixes,
        plan,
    }
}

#[cfg_attr(verus_only, verus_spec(result =>
    requires forall|i: int| 0 <= i < summaries.len() ==> ordered_summary(#[trigger] summaries[i]),
    ensures
        ordered_summary(result),
        forall|i: int, text: Seq<char>|
            0 <= i < summaries.len() && #[trigger] describes(summaries[i], text)
                ==> describes(result, text),
))]
fn alternate(summaries: Vec<Summary>) -> Summary {
    if let Some(strings) = exact_union(&summaries) {
        return Summary::Exact(strings);
    }

    let mut all_prefixes = Vec::new();
    let mut all_suffixes = Vec::new();
    let mut i = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            i <= summaries.len(),
            forall|k: int, text: Seq<char>|
                0 <= k < i && #[trigger] describes(summaries[k], text)
                    ==> (all_prefixes.len() > MAX_STRINGS || includes_prefix(all_prefixes@, text))
                        && (all_suffixes.len() > MAX_STRINGS || includes_suffix(all_suffixes@, text)),
        decreases summaries.len() - i,
    ))]
    while i < summaries.len() {
        // An overflowing set will be replaced with the unknown edge. The
        // opposite edge can still be precise, so stop independently.
        if all_prefixes.len() <= MAX_STRINGS {
            push_all_unique(&mut all_prefixes, &prefixes_of(&summaries[i]));
        }
        if all_suffixes.len() <= MAX_STRINGS {
            push_all_unique(&mut all_suffixes, &suffixes_of(&summaries[i]));
        }
        i += 1;
    }

    let mut plans = Vec::new();
    #[cfg_attr(verus_only, verus_spec(iter =>
        invariant
            iter.seq() == summaries@,
            plans.len() == iter.index(),
            ordered_plans(plans@),
            forall|k: int| 0 <= k < summaries.len() ==> ordered_summary(#[trigger] summaries[k]),
            forall|k: int, text: Seq<char>|
                0 <= k < iter.index() && #[trigger] describes(summaries[k], text)
                    ==> admits(plans[k], text),
    ))]
    for summary in summaries {
        plans.push(plan_of(summary));
    }

    Summary::Partial {
        prefixes: capped(all_prefixes),
        suffixes: capped(all_suffixes),
        plan: any_of(plans),
    }
}

#[cfg_attr(verus_only, verus_spec(result =>
    ensures
        result matches Some(strings) ==> forall|i: int, text: Seq<char>|
            0 <= i < summaries.len() && #[trigger] describes(summaries[i], text)
                ==> includes(strings@, text),
))]
fn exact_union(summaries: &[Summary]) -> Option<Vec<Vec<char>>> {
    let mut out: Vec<Vec<char>> = Vec::new();
    let mut i = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            i <= summaries.len(),
            forall|k: int, text: Seq<char>|
                0 <= k < i && #[trigger] describes(summaries[k], text) ==> includes(out@, text),
        decreases summaries.len() - i,
    ))]
    while i < summaries.len() {
        let Summary::Exact(strings) = &summaries[i] else {
            return None;
        };
        if strings.len() > MAX_STRINGS || out.len() > MAX_STRINGS - strings.len() {
            return None;
        }
        push_all_unique(&mut out, strings);
        i += 1;
    }
    Some(out)
}

#[cfg_attr(verus_only, verus_spec(result =>
    requires ordered_summary(summary),
    ensures
        ordered(result),
        forall|text: Seq<char>| #[trigger] describes(summary, text) ==> admits(result, text),
))]
fn plan_of(summary: Summary) -> Plan {
    match summary {
        Summary::Exact(strings) => {
            proof! {
                included_is_part(strings@);
            }
            any_string(&strings)
        }
        Summary::Partial { plan, .. } => plan,
    }
}

#[cfg_attr(verus_only, verus_spec(result =>
    ensures
        forall|text: Seq<char>|
            #[trigger] describes(*summary, text) ==> includes_prefix(result@, text),
))]
fn prefixes_of(summary: &Summary) -> Vec<Vec<char>> {
    match summary {
        Summary::Exact(strings) => {
            proof! {
                included_is_part(strings@);
            }
            prefixes(strings)
        }
        Summary::Partial { prefixes, .. } => prefixes.clone(),
    }
}

#[cfg_attr(verus_only, verus_spec(result =>
    ensures
        forall|text: Seq<char>|
            #[trigger] describes(*summary, text) ==> includes_suffix(result@, text),
))]
fn suffixes_of(summary: &Summary) -> Vec<Vec<char>> {
    match summary {
        Summary::Exact(strings) => {
            proof! {
                included_is_part(strings@);
            }
            suffixes(strings)
        }
        Summary::Partial { suffixes, .. } => suffixes.clone(),
    }
}

/// The edge every text has: the empty string.
#[cfg_attr(verus_only, verus_spec(result =>
    ensures
        result.len() == 1 && result[0].len() == 0,
        includes(result@, Seq::empty()),
        forall|text: Seq<char>| #[trigger] includes_prefix(result@, text),
        forall|text: Seq<char>| #[trigger] includes_suffix(result@, text),
))]
fn unknown_edges() -> Vec<Vec<char>> {
    vec![Vec::new()]
}

#[cfg_attr(verus_only, verus_spec(result =>
    ensures
        edges.len() <= MAX_STRINGS ==> result@ == edges@,
        edges.len() > MAX_STRINGS ==> result.len() == 1 && result[0].len() == 0,
        forall|text: Seq<char>|
            (edges.len() > MAX_STRINGS || includes_prefix(edges@, text))
                ==> #[trigger] includes_prefix(result@, text),
        forall|text: Seq<char>|
            (edges.len() > MAX_STRINGS || includes_suffix(edges@, text))
                ==> #[trigger] includes_suffix(result@, text),
))]
fn capped(edges: Vec<Vec<char>>) -> Vec<Vec<char>> {
    if edges.len() > MAX_STRINGS {
        unknown_edges()
    } else {
        edges
    }
}

#[cfg_attr(verus_only, verus_spec(result =>
    ensures
        forall|text: Seq<char>|
            #[trigger] includes_prefix(strings@, text) ==> includes_prefix(result@, text),
))]
fn prefixes(strings: &[Vec<char>]) -> Vec<Vec<char>> {
    let mut out = Vec::new();
    let mut i = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            i <= strings.len(),
            forall|k: int, text: Seq<char>|
                0 <= k < i && #[trigger] strings[k]@.is_prefix_of(text)
                    ==> includes_prefix(out@, text),
        decreases strings.len() - i,
    ))]
    while i < strings.len() {
        let string = &strings[i];
        let end = if string.len() < EDGE_LEN {
            string.len()
        } else {
            EDGE_LEN
        };
        push_unique(&mut out, copy_range(string, 0, end));
        i += 1;
    }
    capped(out)
}

#[cfg_attr(verus_only, verus_spec(result =>
    ensures
        forall|text: Seq<char>|
            #[trigger] includes_suffix(strings@, text) ==> includes_suffix(result@, text),
))]
fn suffixes(strings: &[Vec<char>]) -> Vec<Vec<char>> {
    let mut out = Vec::new();
    let mut i = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            i <= strings.len(),
            forall|k: int, text: Seq<char>|
                0 <= k < i && #[trigger] strings[k]@.is_suffix_of(text)
                    ==> includes_suffix(out@, text),
        decreases strings.len() - i,
    ))]
    while i < strings.len() {
        let string = &strings[i];
        let start = if string.len() < EDGE_LEN {
            0
        } else {
            string.len() - EDGE_LEN
        };
        push_unique(&mut out, copy_range(string, start, string.len()));
        i += 1;
    }
    capped(out)
}

#[cfg_attr(verus_only, verus_spec(result =>
    requires
        start <= end <= string.len(),
    ensures
        result@ == string@.subrange(start as int, end as int),
))]
fn copy_range(string: &[char], start: usize, end: usize) -> Vec<char> {
    let mut out = Vec::new();
    let mut i = start;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            start <= i <= end <= string.len(),
            out@ == string@.subrange(start as int, i as int),
        decreases end - i,
    ))]
    while i < end {
        out.push(string[i]);
        i += 1;
    }
    out
}

#[cfg_attr(verus_only, verus_spec(
    ensures
        old(strings).len() <= final(strings).len(),
        covers(final(strings)@, old(strings)@),
        covers(final(strings)@, more@),
))]
fn push_all_unique(strings: &mut Vec<Vec<char>>, more: &[Vec<char>]) {
    let mut i = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            i <= more.len(),
            old(strings).len() <= strings.len(),
            covers(strings@, old(strings)@),
            forall|k: int| 0 <= k < i ==> includes(strings@, #[trigger] more[k]@),
        decreases more.len() - i,
    ))]
    while i < more.len() {
        push_unique(strings, more[i].clone());
        i += 1;
    }
}

#[cfg_attr(verus_only, verus_spec(
    ensures
        includes(final(strings)@, string@),
        old(strings).len() <= final(strings).len(),
        covers(final(strings)@, old(strings)@),
))]
fn push_unique(strings: &mut Vec<Vec<char>>, string: Vec<char>) {
    let mut i = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            i <= strings.len(),
            strings@ == old(strings)@,
        decreases strings.len() - i,
    ))]
    while i < strings.len() {
        if same_chars(&strings[i], &string) {
            return;
        }
        i += 1;
    }
    proof! {
        pushed_is_included(strings@, string);
    }
    strings.push(string);
}

#[cfg_attr(verus_only, verus_spec(result =>
    ensures
        result ==> left@ == right@,
))]
fn same_chars(left: &[char], right: &[char]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let mut i = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            i <= left.len() == right.len(),
            forall|k: int| 0 <= k < i ==> left[k] == right[k],
        decreases left.len() - i,
    ))]
    while i < left.len() {
        if left[i] != right[i] {
            return false;
        }
        i += 1;
    }
    true
}

fn fits(left: usize, right: usize) -> bool {
    proof! {
        assert(left <= 16 && right <= 16 ==> left * right <= 256) by (nonlinear_arith);
    }
    left <= MAX_STRINGS && right <= MAX_STRINGS && left * right <= MAX_STRINGS
}

fn can_join(left: &[Vec<char>], right: &[Vec<char>]) -> bool {
    if !fits(left.len(), right.len()) {
        return false;
    }
    let left_len = max_len(left);
    left_len <= MAX_JOINED_LEN && max_len(right) <= MAX_JOINED_LEN - left_len
}

fn max_len(strings: &[Vec<char>]) -> usize {
    let mut max = 0;
    let mut i = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            i <= strings.len(),
        decreases strings.len() - i,
    ))]
    while i < strings.len() {
        if strings[i].len() > max {
            max = strings[i].len();
        }
        i += 1;
    }
    max
}

#[cfg_attr(verus_only, verus_spec(result =>
    ensures
        joins(left@, right@, result@),
))]
fn join_all(left: &[Vec<char>], right: &[Vec<char>]) -> Vec<Vec<char>> {
    let mut out = Vec::new();
    let mut i = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            i <= left.len(),
            forall|m: int, n: int|
                #![trigger left[m], right[n]]
                0 <= m < i && 0 <= n < right.len() ==> includes(out@, left[m]@ + right[n]@),
        decreases left.len() - i,
    ))]
    while i < left.len() {
        let mut j = 0;
        #[cfg_attr(verus_only, verus_spec(
            invariant
                i < left.len(),
                j <= right.len(),
                forall|m: int, n: int|
                    #![trigger left[m], right[n]]
                    0 <= m < i && 0 <= n < right.len() ==> includes(out@, left[m]@ + right[n]@),
                forall|n: int|
                    0 <= n < j ==> includes(out@, left[i as int]@ + (#[trigger] right[n])@),
            decreases right.len() - j,
        ))]
        while j < right.len() {
            push_unique(&mut out, join(&left[i], &right[j]));
            j += 1;
        }
        i += 1;
    }
    proof! {
        joined_pairs_join(left@, right@, out@);
    }
    out
}

#[cfg_attr(verus_only, verus_spec(result =>
    ensures
        result@ == left@ + right@,
))]
fn join(left: &[char], right: &[char]) -> Vec<char> {
    let mut out = copy_range(left, 0, left.len());
    let mut i = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            i <= right.len(),
            out@ == left@ + right@.take(i as int),
        decreases right.len() - i,
    ))]
    while i < right.len() {
        out.push(right[i]);
        i += 1;
    }
    out
}

/// A plan satisfied by any document containing at least one of the strings.
#[cfg_attr(verus_only, verus_spec(result =>
    ensures
        ordered(result),
        forall|text: Seq<char>|
            #[trigger] includes_within(strings@, text) ==> admits(result, text),
))]
fn any_string(strings: &[Vec<char>]) -> Plan {
    let mut plans = Vec::new();
    let mut i = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            i <= strings.len(),
            plans.len() == i,
            ordered_plans(plans@),
            forall|k: int| 0 <= k < i ==> admits(#[trigger] plans[k], strings[k]@),
        decreases strings.len() - i,
    ))]
    while i < strings.len() {
        plans.push(string_plan(&strings[i]));
        i += 1;
    }
    let plan = any_of(plans);
    proof! {
        assert forall|text: Seq<char>| #[trigger] includes_within(strings@, text)
            implies admits(plan, text) by {
            let k = choose|k: int|
                0 <= k < strings.len() && occurs((#[trigger] strings@[k])@, text);
            admits_part(plans[k], strings[k]@, text);
        }
    }
    plan
}

#[cfg_attr(verus_only, verus_spec(result =>
    ensures
        ordered(result),
        admits(result, string@),
        string.len() < 3 ==> result matches Plan::All,
        string.len() >= 3 ==> (result matches Plan::And(grams)
            && strict(grams@) && all_occur(grams@, string@)
            && forall|k: int| 0 <= k < string.len() - 2 ==>
                grams@.to_set().contains(#[trigger] window(string@, k))),
))]
fn string_plan(string: &[char]) -> Plan {
    if string.len() < 3 {
        return Plan::All;
    }
    let mut trigrams = Vec::new();
    // Keep a second potential period after a non-repeating header.
    let mut anchor = 0;
    let mut pivot = 256;
    let mut i = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            3 <= string.len(),
            anchor <= i <= string.len() - 2,
            all_occur(trigrams@, string@),
            trigrams.len() <= INSERT_LIMIT ==> strict(trigrams@),
            forall|k: int| 0 <= k < i ==>
                trigrams@.to_set().contains(#[trigger] window(string@, k)),
        decreases string.len() - i,
    ))]
    while i < string.len() - 2 {
        if i >= pivot {
            anchor = i;
            pivot = i.saturating_mul(2);
        }
        let base = if i > anchor
            && string.len() - i >= 4
            && string[i..i + 4] == string[anchor..anchor + 4]
        {
            anchor
        } else {
            0
        };
        let next = runs::repeat_end(string, i, base);
        if next > i {
            proof! {
                runs::covered(string@, i as int, next as int, i - base, trigrams@.to_set());
            }
            i = next;
            continue;
        }
        // Keep the scalar path near a possible prefix match. This lets
        // odd periods trigger at their first repetition too.
        if trigrams.len() >= INSERT_LIMIT
            && string.len() - i >= 7
            && !runs::near(string, i, 0)
            && !runs::near(string, i, anchor)
        {
            trigrams::append_four(&mut trigrams, string, i);
            i += 4;
            continue;
        }
        let trigram = Trigram([string[i], string[i + 1], string[i + 2]]);
        proof! {
            occurs_at(trigram.0@, string@, i as int);
            assert(trigram == window(string@, i as int));
            trigrams@.lemma_push_to_set_commute(trigram);
        }
        if trigrams.len() < INSERT_LIMIT {
            insert_trigram(&mut trigrams, trigram);
        } else {
            trigrams.push(trigram);
        }
        i += 1;
    }
    if trigrams.len() > INSERT_LIMIT {
        trigrams::canonicalize(&mut trigrams);
    }
    proof! {
        trigrams_occur_within(trigrams@, string@);
    }
    Plan::And(trigrams)
}

#[cfg_attr(verus_only, verus_spec(result =>
    requires ordered_plans(plans@),
    ensures
        ordered(result),
        forall|i: int, doc: Seq<char>|
            0 <= i < plans.len() && #[trigger] holds(plans[i], doc) ==> holds(result, doc),
))]
fn any_of(plans: Vec<Plan>) -> Plan {
    let mut i = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            i <= plans.len(),
        decreases plans.len() - i,
    ))]
    while i < plans.len() {
        if let Plan::All = plans[i] {
            return Plan::All;
        }
        i += 1;
    }
    if plans.len() == 1 {
        let mut plans = plans;
        return plans.remove(0);
    }
    proof! {
        holds_unfolds();
    }
    Plan::Or(plans)
}

#[cfg_attr(verus_only, verus_spec(result =>
    requires ordered(left), ordered(right),
    ensures
        ordered(result),
        forall|doc: Seq<char>|
            #[trigger] holds(left, doc) && #[trigger] holds(right, doc) ==> holds(result, doc),
))]
fn both(left: Plan, right: Plan) -> Plan {
    proof! {
        holds_unfolds();
    }
    match (left, right) {
        (Plan::All, plan) | (plan, Plan::All) => plan,
        (Plan::And(mut left), Plan::And(right)) => {
            insert_trigrams(&mut left, &right);
            Plan::And(left)
        }
        (Plan::AllOf(mut plans), Plan::AllOf(more)) => {
            push_conjuncts(&mut plans, more);
            Plan::AllOf(plans)
        }
        (Plan::AllOf(mut plans), plan) | (plan, Plan::AllOf(mut plans)) => {
            push_conjunct(&mut plans, plan);
            Plan::AllOf(plans)
        }
        (left, right) => Plan::AllOf(vec![left, right]),
    }
}

#[cfg_attr(verus_only, verus_spec(
    requires ordered_plans(old(plans)@), ordered_plans(more@),
    ensures
        ordered_plans(final(plans)@),
        forall|doc: Seq<char>|
            #[trigger] all_hold(old(plans)@, doc) && all_hold(more@, doc)
                ==> all_hold(final(plans)@, doc),
))]
fn push_conjuncts(plans: &mut Vec<Plan>, more: Vec<Plan>) {
    #[cfg_attr(verus_only, verus_spec(iter =>
        invariant
            iter.seq() == more@,
            ordered_plans(more@),
            ordered_plans(plans@),
            forall|doc: Seq<char>|
                #[trigger] all_hold(old(plans)@, doc) && all_hold(more@, doc)
                    ==> all_hold(plans@, doc),
    ))]
    for plan in more {
        push_conjunct(plans, plan);
    }
}

/// Adds a conjunct, folding plain trigrams into an existing `And`.
#[cfg_attr(verus_only, verus_spec(
    requires ordered_plans(old(plans)@), ordered(plan),
    ensures
        ordered_plans(final(plans)@),
        forall|doc: Seq<char>|
            #[trigger] all_hold(old(plans)@, doc) && holds(plan, doc)
                ==> all_hold(final(plans)@, doc),
))]
fn push_conjunct(plans: &mut Vec<Plan>, plan: Plan) {
    if let Plan::And(more) = &plan {
        let mut i = 0;
        #[cfg_attr(verus_only, verus_spec(
            invariant
                i <= plans.len(),
                plans@ == old(plans)@,
                ordered_plans(plans@), ordered(plan),
                plan == Plan::And(*more),
            decreases plans.len() - i,
        ))]
        while i < plans.len() {
            if let Plan::And(trigrams) = &mut plans[i] {
                insert_trigrams(trigrams, more);
                proof! {
                    holds_unfolds();
                }
                return;
            }
            i += 1;
        }
    }
    plans.push(plan);
}

#[cfg_attr(verus_only, verus_spec(
    ensures
        strict(old(trigrams)@) && strict(more@) ==> strict(final(trigrams)@)
            && final(trigrams)@.to_set() == old(trigrams)@.to_set().union(more@.to_set()),
        forall|doc: Seq<char>|
            #[trigger] all_occur(old(trigrams)@, doc) && all_occur(more@, doc)
                ==> all_occur(final(trigrams)@, doc),
))]
fn insert_trigrams(trigrams: &mut Vec<Trigram>, more: &[Trigram]) {
    // Small additions such as a join boundary rarely justify copying
    // the existing vector. A long second literal warrants a linear merge.
    if more.len() >= 16 {
        *trigrams = union::merge(trigrams, more);
        return;
    }
    let mut i = 0;
    #[cfg_attr(verus_only, verus_spec(
        invariant
            i <= more.len(),
            strict(old(trigrams)@) ==> strict(trigrams@)
                && trigrams@.to_set() == old(trigrams)@.to_set().union(more@.take(i as int).to_set()),
            forall|doc: Seq<char>|
                #[trigger] all_occur(old(trigrams)@, doc) && all_occur(more@, doc)
                    ==> all_occur(trigrams@, doc),
        decreases more.len() - i,
    ))]
    while i < more.len() {
        insert_trigram(trigrams, more[i]);
        proof! {
            union::take_one(more@, i as int);
            if strict(old(trigrams)@) {
                assert(trigrams@.to_set() =~= old(trigrams)@.to_set().union(more@.take(i + 1).to_set()));
            }
        }
        i += 1;
    }
    proof! {
        assert(more@.take(i as int) =~= more@);
    }
}

/// Inserts into a sorted, duplicate-free list.
#[cfg_attr(verus_only, verus_spec(
    ensures
        strict(old(trigrams)@) ==> strict(final(trigrams)@) &&
            final(trigrams)@.to_set() == old(trigrams)@.to_set().insert(trigram),
        forall|doc: Seq<char>|
            #[trigger] all_occur(old(trigrams)@, doc) && occurs(trigram.0@, doc)
                ==> all_occur(final(trigrams)@, doc),
))]
fn insert_trigram(trigrams: &mut Vec<Trigram>, trigram: Trigram) {
    let mut low = 0;
    let mut high = trigrams.len();
    #[cfg_attr(verus_only, verus_spec(
        invariant
            low <= high <= trigrams.len(),
            trigrams@ == old(trigrams)@,
            strict(trigrams@) ==> forall|j: int| 0 <= j < low ==>
                packed(#[trigger] trigrams@[j]) < packed(trigram),
            strict(trigrams@) ==> forall|j: int| high <= j < trigrams.len() ==>
                packed(trigram) <= packed(#[trigger] trigrams@[j]),
        decreases high - low,
    ))]
    while low < high {
        let mid = low + (high - low) / 2;
        if precedes(&trigrams[mid], &trigram) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    if low == trigrams.len() || precedes(&trigram, &trigrams[low]) {
        proof! {
            if strict(trigrams@) {
                trigrams::inserted(trigrams@, low as int, trigram);
            }
        }
        trigrams.insert(low, trigram);
    }
    proof! {
        if strict(old(trigrams)@) && trigrams.len() == old(trigrams).len() {
            trigrams::injective(trigrams@[low as int], trigram);
            assert(trigrams@.contains(trigram));
            assert(trigrams@.to_set() =~= trigrams@.to_set().insert(trigram));
        }
    }
}

#[cfg_attr(verus_only, verus_spec(result =>
    ensures result == (packed(*left) < packed(*right)),
))]
fn precedes(left: &Trigram, right: &Trigram) -> bool {
    let (l, r) = (&left.0, &right.0);
    proof! {
        trigrams::lexicographic(*left, *right);
    }
    if l[0] != r[0] {
        return l[0] < r[0];
    }
    if l[1] != r[1] {
        return l[1] < r[1];
    }
    l[2] < r[2]
}
