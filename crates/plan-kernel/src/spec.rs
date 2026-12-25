//! Spec for `plan`.

use vstd::prelude::*;

use crate::{Plan, Shape};

verus! {

/// `text` appears somewhere in `doc` as consecutive characters.
pub open spec fn occurs(text: Seq<char>, doc: Seq<char>) -> bool {
    exists|start: int|
        0 <= start <= doc.len() - text.len() && #[trigger] doc.subrange(start, start + text.len())
            == text
}

/// `shape` describes the whole of `text`.
pub open spec fn matches(shape: Shape, text: Seq<char>) -> bool
    decreases shape,
{
    match shape {
        Shape::Opaque => true,
        Shape::Literal(chars) => text == chars@,
        // `text` splits into one piece per part, in order.
        Shape::Concat(parts) => exists|pieces: Seq<Seq<char>>|
            {
                &&& #[trigger] pieces.flatten() == text
                &&& pieces.len() == parts.len()
                &&& forall|i: int| 0 <= i < parts.len() ==> matches(#[trigger] parts[i], pieces[i])
            },
        // Some branch matches; with no branches nothing does.
        Shape::Alternate(branches) => exists|i: int|
            0 <= i < branches.len() && matches(#[trigger] branches[i], text),
        // `text` splits into one or more pieces, each matching the body.
        Shape::AtLeastOnce(body) => exists|pieces: Seq<Seq<char>>|
            {
                &&& #[trigger] pieces.flatten() == text
                &&& pieces.len() >= 1
                &&& forall|i: int| 0 <= i < pieces.len() ==> matches(*body, #[trigger] pieces[i])
            },
    }
}

/// Every conjunction is in strictly increasing trigram order, including
/// the ones nested inside alternations and compound plans.
pub open spec fn ordered(plan: Plan) -> bool
    decreases plan,
{
    match plan {
        Plan::All => true,
        Plan::And(grams) => crate::trigrams::strict(grams@),
        Plan::Or(plans) => forall|i: int| 0 <= i < plans@.len() ==> ordered(#[trigger] plans@[i]),
        Plan::AllOf(plans) => forall|i: int| 0 <= i < plans@.len() ==> ordered(#[trigger] plans@[i]),
    }
}

/// `doc` satisfies `plan`.
pub open spec fn holds(plan: Plan, doc: Seq<char>) -> bool
    decreases plan,
{
    match plan {
        Plan::All => true,
        Plan::And(trigrams) => forall|i: int|
            0 <= i < trigrams.len() ==> occurs((#[trigger] trigrams[i]).0@, doc),
        Plan::Or(plans) => exists|i: int| 0 <= i < plans.len() && holds(#[trigger] plans[i], doc),
        Plan::AllOf(plans) => forall|i: int|
            0 <= i < plans.len() ==> holds(#[trigger] plans[i], doc),
    }
}

} // verus!
