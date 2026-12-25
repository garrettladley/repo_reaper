//! Lemmas for the soundness proof of `plan`.
use vstd::prelude::*;

use crate::{Plan, Shape, Summary, Trigram, spec::*};

verus! {

pub(crate) open spec fn includes(strings: Seq<Vec<char>>, text: Seq<char>) -> bool {
    exists|i: int| 0 <= i < strings.len() && (#[trigger] strings[i])@ == text
}

pub(crate) open spec fn includes_prefix(strings: Seq<Vec<char>>, text: Seq<char>) -> bool {
    exists|i: int| 0 <= i < strings.len() && (#[trigger] strings[i])@.is_prefix_of(text)
}

pub(crate) open spec fn includes_suffix(strings: Seq<Vec<char>>, text: Seq<char>) -> bool {
    exists|i: int| 0 <= i < strings.len() && (#[trigger] strings[i])@.is_suffix_of(text)
}

/// Some string occurs in `text`.
pub(crate) open spec fn includes_within(strings: Seq<Vec<char>>, text: Seq<char>) -> bool {
    exists|i: int| 0 <= i < strings.len() && occurs((#[trigger] strings[i])@, text)
}

/// Whatever is known of a text from `few` is known from `many`.
pub(crate) open spec fn covers(many: Seq<Vec<char>>, few: Seq<Vec<char>>) -> bool {
    &&& forall|text: Seq<char>| #[trigger] includes(few, text) ==> includes(many, text)
    &&& forall|text: Seq<char>| #[trigger]
        includes_prefix(few, text) ==> includes_prefix(many, text)
    &&& forall|text: Seq<char>| #[trigger]
        includes_suffix(few, text) ==> includes_suffix(many, text)
}

/// `joined` covers a string of `left` followed by a string of `right`, whichever
/// ends of the two are known.
pub(crate) open spec fn joins(
    left: Seq<Vec<char>>,
    right: Seq<Vec<char>>,
    joined: Seq<Vec<char>>,
) -> bool {
    &&& forall|a: Seq<char>, b: Seq<char>| #[trigger]
        includes(left, a) && #[trigger] includes(right, b) ==> includes(joined, a + b)
    &&& forall|a: Seq<char>, b: Seq<char>| #[trigger]
        includes(left, a) && #[trigger] includes_prefix(right, b) ==> includes_prefix(joined, a + b)
    &&& forall|a: Seq<char>, b: Seq<char>| #[trigger]
        includes_suffix(left, a) && #[trigger] includes(right, b) ==> includes_suffix(joined, a + b)
    &&& forall|a: Seq<char>, b: Seq<char>| #[trigger]
        includes_suffix(left, a) && #[trigger] includes_prefix(right, b) ==> includes_within(
            joined,
            a + b,
        )
}

/// Every document containing `text` satisfies `plan`.
pub(crate) open spec fn admits(plan: Plan, text: Seq<char>) -> bool {
    forall|doc: Seq<char>| #[trigger] occurs(text, doc) ==> holds(plan, doc)
}

pub(crate) open spec fn ordered_summary(summary: Summary) -> bool {
    match summary {
        Summary::Exact(_) => true,
        Summary::Partial { plan, .. } => ordered(plan),
    }
}

pub(crate) open spec fn ordered_plans(plans: Seq<Plan>) -> bool {
    forall|i: int| 0 <= i < plans.len() ==> ordered(#[trigger] plans[i])
}

pub(crate) open spec fn all_hold(plans: Seq<Plan>, doc: Seq<char>) -> bool {
    forall|i: int| 0 <= i < plans.len() ==> holds(#[trigger] plans[i], doc)
}

pub(crate) open spec fn some_holds(plans: Seq<Plan>, doc: Seq<char>) -> bool {
    exists|i: int| 0 <= i < plans.len() && holds(#[trigger] plans[i], doc)
}

pub(crate) open spec fn all_occur(trigrams: Seq<Trigram>, doc: Seq<char>) -> bool {
    forall|i: int| 0 <= i < trigrams.len() ==> occurs((#[trigger] trigrams[i]).0@, doc)
}

/// The invariant behind the kernel: `summary` is true of `text`.
pub(crate) open spec fn describes(summary: Summary, text: Seq<char>) -> bool {
    match summary {
        Summary::Exact(strings) => includes(strings@, text),
        Summary::Partial { prefixes, suffixes, plan } => {
            &&& includes_prefix(prefixes@, text)
            &&& includes_suffix(suffixes@, text)
            &&& admits(plan, text)
        },
    }
}

/// `text` splits into pieces matching `parts` in order.
pub(crate) open spec fn matches_all(parts: Seq<Shape>, text: Seq<char>) -> bool {
    exists|pieces: Seq<Seq<char>>|
        {
            &&& #[trigger] pieces.flatten() == text
            &&& pieces.len() == parts.len()
            &&& forall|i: int| 0 <= i < parts.len() ==> matches(#[trigger] parts[i], pieces[i])
        }
}

/// `holds`, one level down, in terms of sequences.
pub(crate) proof fn holds_unfolds()
    ensures
        forall|plan: Plan, doc: Seq<char>| #[trigger]
            holds(plan, doc) == match plan {
                Plan::All => true,
                Plan::And(trigrams) => all_occur(trigrams@, doc),
                Plan::Or(plans) => some_holds(plans@, doc),
                Plan::AllOf(plans) => all_hold(plans@, doc),
            },
{
    assert forall|plan: Plan, doc: Seq<char>| #[trigger]
        holds(plan, doc) == match plan {
            Plan::All => true,
            Plan::And(trigrams) => all_occur(trigrams@, doc),
            Plan::Or(plans) => some_holds(plans@, doc),
            Plan::AllOf(plans) => all_hold(plans@, doc),
        } by {
        match plan {
            Plan::Or(plans) => {
                if some_holds(plans@, doc) {
                    let i = choose|i: int|
                        0 <= i < plans@.len() && holds(#[trigger] plans@[i], doc);
                    assert(holds(plans[i], doc));
                }
                if holds(plan, doc) {
                    let i = choose|i: int| 0 <= i < plans.len() && holds(#[trigger] plans[i], doc);
                    assert(holds(plans@[i], doc));
                }
            },
            _ => {},
        }
    }
}

pub(crate) proof fn occurs_at(text: Seq<char>, doc: Seq<char>, start: int)
    requires
        0 <= start <= doc.len() - text.len(),
        forall|i: int| 0 <= i < text.len() ==> text[i] == doc[start + i],
    ensures
        occurs(text, doc),
{
    assert(doc.subrange(start, start + text.len()) =~= text);
}

pub(crate) proof fn occurs_within(inner: Seq<char>, outer: Seq<char>, doc: Seq<char>)
    requires
        occurs(inner, outer),
        occurs(outer, doc),
    ensures
        occurs(inner, doc),
{
    let i = choose|i: int|
        0 <= i <= outer.len() - inner.len() && #[trigger] outer.subrange(i, i + inner.len())
            == inner;
    let j = choose|j: int|
        0 <= j <= doc.len() - outer.len() && #[trigger] doc.subrange(j, j + outer.len()) == outer;
    assert forall|k: int| 0 <= k < inner.len() implies inner[k] == doc[i + j + k] by {
        assert(inner[k] == outer[i + k]);
        assert(outer[i + k] == doc[j + i + k]);
    }
    occurs_at(inner, doc, i + j);
}

/// Both sides of a joined text occur wherever the whole does.
pub(crate) proof fn sides_occur(left: Seq<char>, right: Seq<char>)
    ensures
        occurs(left, left + right),
        occurs(right, left + right),
{
    occurs_at(left, left + right, 0);
    occurs_at(right, left + right, left.len() as int);
}

/// A suffix of one text and a prefix of the next meet where the texts join.
pub(crate) proof fn edges_meet(
    suffix: Seq<char>,
    left: Seq<char>,
    prefix: Seq<char>,
    right: Seq<char>,
)
    requires
        suffix.is_suffix_of(left),
        prefix.is_prefix_of(right),
    ensures
        occurs(suffix + prefix, left + right),
{
    occurs_at(suffix + prefix, left + right, left.len() - suffix.len());
}

pub(crate) proof fn admits_part(plan: Plan, part: Seq<char>, whole: Seq<char>)
    requires
        admits(plan, part),
        occurs(part, whole),
    ensures
        admits(plan, whole),
{
    assert forall|doc: Seq<char>| #[trigger] occurs(whole, doc) implies holds(plan, doc) by {
        occurs_within(part, whole, doc);
    }
}

pub(crate) proof fn trigrams_occur_within(trigrams: Seq<Trigram>, text: Seq<char>)
    requires
        all_occur(trigrams, text),
    ensures
        forall|doc: Seq<char>| #[trigger] occurs(text, doc) ==> all_occur(trigrams, doc),
{
    assert forall|doc: Seq<char>| #[trigger] occurs(text, doc) implies all_occur(trigrams, doc) by {
        assert forall|i: int| 0 <= i < trigrams.len() implies occurs(
            (#[trigger] trigrams[i]).0@,
            doc,
        ) by {
            occurs_within(trigrams[i].0@, text, doc);
        }
    }
}

/// A text is a prefix, a suffix and a part of itself.
pub(crate) proof fn included_is_part(strings: Seq<Vec<char>>)
    ensures
        forall|text: Seq<char>| #[trigger]
            includes(strings, text) ==> includes_prefix(strings, text) && includes_suffix(
                strings,
                text,
            ) && includes_within(strings, text),
{
    assert forall|text: Seq<char>| #[trigger] includes(strings, text) implies includes_prefix(
        strings,
        text,
    ) && includes_suffix(strings, text) && includes_within(strings, text) by {
        let i = choose|i: int| 0 <= i < strings.len() && (#[trigger] strings[i])@ == text;
        assert(strings[i]@.is_prefix_of(text));
        assert(strings[i]@.is_suffix_of(text));
        occurs_at(strings[i]@, text, 0);
    }
}

pub(crate) proof fn included_strings_are_covered(many: Seq<Vec<char>>, few: Seq<Vec<char>>)
    requires
        forall|k: int| 0 <= k < few.len() ==> includes(many, (#[trigger] few[k])@),
    ensures
        covers(many, few),
{
    assert forall|text: Seq<char>| #[trigger] includes_prefix(few, text) implies includes_prefix(
        many,
        text,
    ) by {
        let k = choose|k: int| 0 <= k < few.len() && (#[trigger] few[k])@.is_prefix_of(text);
        assert(includes(many, few[k]@));
    }
    assert forall|text: Seq<char>| #[trigger] includes_suffix(few, text) implies includes_suffix(
        many,
        text,
    ) by {
        let k = choose|k: int| 0 <= k < few.len() && (#[trigger] few[k])@.is_suffix_of(text);
        assert(includes(many, few[k]@));
    }
}

pub(crate) proof fn pushed_is_included(strings: Seq<Vec<char>>, string: Vec<char>)
    ensures
        includes(strings.push(string), string@),
        covers(strings.push(string), strings),
{
    let pushed = strings.push(string);
    assert(pushed[strings.len() as int]@ == string@);
    assert forall|k: int| 0 <= k < strings.len() implies includes(
        pushed,
        (#[trigger] strings[k])@,
    ) by {
        assert(pushed[k] == strings[k]);
    }
    included_strings_are_covered(pushed, strings);
}

pub(crate) proof fn joined_pairs_join(
    left: Seq<Vec<char>>,
    right: Seq<Vec<char>>,
    joined: Seq<Vec<char>>,
)
    requires
        forall|m: int, n: int|
            #![trigger left[m], right[n]]
            0 <= m < left.len() && 0 <= n < right.len() ==> includes(joined, left[m]@ + right[n]@),
    ensures
        joins(left, right, joined),
{
    assert forall|a: Seq<char>, b: Seq<char>| #[trigger]
        includes(left, a) && #[trigger] includes_prefix(right, b) implies includes_prefix(
        joined,
        a + b,
    ) by {
        let m = choose|m: int| 0 <= m < left.len() && (#[trigger] left[m])@ == a;
        let n = choose|n: int| 0 <= n < right.len() && (#[trigger] right[n])@.is_prefix_of(b);
        let k = choose|k: int|
            0 <= k < joined.len() && (#[trigger] joined[k])@ == left[m]@ + right[n]@;
        assert(joined[k]@.is_prefix_of(a + b));
    }
    assert forall|a: Seq<char>, b: Seq<char>| #[trigger]
        includes_suffix(left, a) && #[trigger] includes(right, b) implies includes_suffix(
        joined,
        a + b,
    ) by {
        let m = choose|m: int| 0 <= m < left.len() && (#[trigger] left[m])@.is_suffix_of(a);
        let n = choose|n: int| 0 <= n < right.len() && (#[trigger] right[n])@ == b;
        let k = choose|k: int|
            0 <= k < joined.len() && (#[trigger] joined[k])@ == left[m]@ + right[n]@;
        assert(joined[k]@.is_suffix_of(a + b));
    }
    assert forall|a: Seq<char>, b: Seq<char>| #[trigger]
        includes_suffix(left, a) && #[trigger] includes_prefix(right, b) implies includes_within(
        joined,
        a + b,
    ) by {
        let m = choose|m: int| 0 <= m < left.len() && (#[trigger] left[m])@.is_suffix_of(a);
        let n = choose|n: int| 0 <= n < right.len() && (#[trigger] right[n])@.is_prefix_of(b);
        edges_meet(left[m]@, a, right[n]@, b);
        let k = choose|k: int|
            0 <= k < joined.len() && (#[trigger] joined[k])@ == left[m]@ + right[n]@;
        assert(occurs(joined[k]@, a + b));
    }
}

/// Splits a match of `parts` into a match of all but the last, and the last.
proof fn split_last_part(parts: Seq<Shape>, text: Seq<char>) -> (sides: (Seq<char>, Seq<char>))
    requires
        parts.len() > 0,
        matches_all(parts, text),
    ensures
        matches_all(parts.drop_last(), sides.0),
        matches(parts.last(), sides.1),
        text == sides.0 + sides.1,
{
    let pieces = choose|pieces: Seq<Seq<char>>|
        {
            &&& #[trigger] pieces.flatten() == text
            &&& pieces.len() == parts.len()
            &&& forall|i: int| 0 <= i < parts.len() ==> matches(#[trigger] parts[i], pieces[i])
        };
    let front = pieces.drop_last();
    front.lemma_flatten_push(pieces.last());
    assert(front.push(pieces.last()) =~= pieces);
    assert forall|i: int| 0 <= i < parts.drop_last().len() implies matches(
        #[trigger] parts.drop_last()[i],
        front[i],
    ) by {
        assert(matches(parts[i], pieces[i]));
    }
    assert(matches(parts[parts.len() - 1], pieces[parts.len() - 1]));
    (front.flatten(), pieces.last())
}

pub(crate) proof fn last_part_splits_off(parts: Seq<Shape>)
    requires
        parts.len() > 0,
    ensures
        forall|text: Seq<char>| #[trigger]
            matches_all(parts, text) ==> exists|a: Seq<char>, b: Seq<char>| #[trigger]
                matches_all(parts.drop_last(), a) && #[trigger] matches(parts.last(), b) && text
                    == a + b,
{
    assert forall|text: Seq<char>| #[trigger] matches_all(parts, text) implies exists|
        a: Seq<char>,
        b: Seq<char>,
    | #[trigger]
        matches_all(parts.drop_last(), a) && #[trigger] matches(parts.last(), b) && text == a
            + b by {
        let (a, b) = split_last_part(parts, text);
    }
}

/// The first piece starts the whole text and the last piece ends it.
pub(crate) proof fn outer_pieces(pieces: Seq<Seq<char>>)
    requires
        pieces.len() >= 1,
    ensures
        pieces.first().is_prefix_of(pieces.flatten()),
        pieces.last().is_suffix_of(pieces.flatten()),
{
    assert(pieces.flatten() == pieces.first() + pieces.drop_first().flatten());
    pieces.drop_last().lemma_flatten_push(pieces.last());
    assert(pieces.drop_last().push(pieces.last()) =~= pieces);
}

pub(crate) proof fn concat_matches_all(shape: Shape)
    ensures
        shape matches Shape::Concat(parts) ==> forall|text: Seq<char>| #[trigger]
            matches(shape, text) ==> matches_all(parts@, text),
{
    if let Shape::Concat(parts) = shape {
        assert forall|text: Seq<char>| #[trigger] matches(shape, text) implies matches_all(
            parts@,
            text,
        ) by {
            let pieces = choose|pieces: Seq<Seq<char>>|
                {
                    &&& #[trigger] pieces.flatten() == text
                    &&& pieces.len() == parts.len()
                    &&& forall|i: int|
                        0 <= i < parts.len() ==> matches(#[trigger] parts[i], pieces[i])
                };
            assert forall|i: int| 0 <= i < parts@.len() implies matches(
                #[trigger] parts@[i],
                pieces[i],
            ) by {
                assert(matches(parts[i], pieces[i]));
            }
        }
    }
}

/// A repetition starts and ends with a match of its body, so what is known of
/// the body's edges and trigrams is true of the repetition too.
pub(crate) proof fn body_describes_repetition(
    shape: Shape,
    prefixes: Seq<Vec<char>>,
    suffixes: Seq<Vec<char>>,
    plan: Plan,
)
    requires
        shape matches Shape::AtLeastOnce(body) && forall|text: Seq<char>| #[trigger]
            matches(*body, text) ==> includes_prefix(prefixes, text) && includes_suffix(
                suffixes,
                text,
            ) && admits(plan, text),
    ensures
        forall|text: Seq<char>| #[trigger]
            matches(shape, text) ==> includes_prefix(prefixes, text) && includes_suffix(
                suffixes,
                text,
            ) && admits(plan, text),
{
    if let Shape::AtLeastOnce(body) = shape {
        assert forall|text: Seq<char>| #[trigger] matches(shape, text) implies includes_prefix(
            prefixes,
            text,
        ) && includes_suffix(suffixes, text) && admits(plan, text) by {
            let pieces = choose|pieces: Seq<Seq<char>>|
                {
                    &&& #[trigger] pieces.flatten() == text
                    &&& pieces.len() >= 1
                    &&& forall|i: int|
                        0 <= i < pieces.len() ==> matches(*body, #[trigger] pieces[i])
                };
            let first = pieces[0];
            let last = pieces[pieces.len() - 1];
            assert(matches(*body, first) && matches(*body, last));
            outer_pieces(pieces);

            let p = choose|i: int|
                0 <= i < prefixes.len() && (#[trigger] prefixes[i])@.is_prefix_of(first);
            assert(prefixes[p]@.is_prefix_of(text));
            let s = choose|i: int|
                0 <= i < suffixes.len() && (#[trigger] suffixes[i])@.is_suffix_of(last);
            assert(suffixes[s]@.is_suffix_of(text));
            occurs_at(first, text, 0);
            admits_part(plan, first, text);
        }
    }
}

/// `abcd+efg` matches `abcddefg`.
proof fn spec_accepts_a_repeated_quantifier(
    abc: Vec<char>,
    d: Vec<char>,
    efg: Vec<char>,
    parts: Vec<Shape>,
)
    requires
        abc@ == seq!['a', 'b', 'c'],
        d@ == seq!['d'],
        efg@ == seq!['e', 'f', 'g'],
        parts@ == seq![
            Shape::Literal(abc),
            Shape::AtLeastOnce(Box::new(Shape::Literal(d))),
            Shape::Literal(efg),
        ],
    ensures
        matches(Shape::Concat(parts), seq!['a', 'b', 'c', 'd', 'd', 'e', 'f', 'g']),
{
    let text = seq!['a', 'b', 'c', 'd', 'd', 'e', 'f', 'g'];

    let repeated = seq![d@, d@];
    assert(repeated.flatten() =~= seq!['d', 'd']) by {
        reveal_with_fuel(Seq::<_>::flatten, 3);
    }
    assert(matches(Shape::Literal(d), d@));
    assert(matches(parts[1], repeated.flatten()));

    let pieces = seq![abc@, seq!['d', 'd'], efg@];
    assert(pieces.flatten() =~= text) by {
        reveal_with_fuel(Seq::<_>::flatten, 4);
    }
    assert(matches(parts[0], pieces[0]));
    assert(matches(parts[2], pieces[2]));
    let shape = Shape::Concat(parts);
    match shape {
        Shape::Concat(same) => {
            assert forall|i: int| 0 <= i < same.len() implies matches(
                #[trigger] same[i],
                pieces[i],
            ) by {
                assert(i == 0 || i == 1 || i == 2);
            }
        },
        _ => {},
    }
}

/// Requiring `bce` for `abcd+efg` rejects a match.
proof fn spec_rejects_joining_across_a_quantifier(required: Vec<Trigram>)
    requires
        required@ == seq![Trigram(['b', 'c', 'e'])],
    ensures
        !holds(Plan::And(required), seq!['a', 'b', 'c', 'd', 'd', 'e', 'f', 'g']),
{
    let text = seq!['a', 'b', 'c', 'd', 'd', 'e', 'f', 'g'];
    let bce = required@[0].0@;
    assert(bce[0] == 'b' && bce[1] == 'c' && bce[2] == 'e');
    if occurs(bce, text) {
        let start = choose|start: int|
            0 <= start <= text.len() - bce.len() && #[trigger] text.subrange(
                start,
                start + bce.len(),
            ) == bce;
        assert(text[start + 1] == bce[1]);
        assert(text[start + 2] == bce[2]);
    }
    holds_unfolds();
}

} // verus!
