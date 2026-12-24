//! A contiguous literal that must occur in every match of a shape.

#[cfg(verus_only)]
use vstd::prelude::*;

use crate::Shape;
#[cfg(verus_only)]
use crate::{
    proof::{occurs_at, occurs_within},
    spec::*,
};

#[cfg(verus_only)]
verus! {
    proof fn inner_piece(parts:Seq<Seq<char>>, i:int)
        requires 0 <= i < parts.len(),
        ensures occurs(parts[i],parts.flatten()),
        decreases i,
    {
        let tail = parts.drop_first();
        let doc = parts.flatten();
        assert(doc == parts.first()+tail.flatten());
        if i == 0 {
            occurs_at(parts[i],doc,0);
        } else {
            inner_piece(tail,i-1);
            assert(tail[i-1] == parts[i]);
            occurs_at(tail.flatten(),doc,parts.first().len() as int);
            occurs_within(parts[i],tail.flatten(),doc);
        }
    }

    proof fn lift_component(parts: Vec<Shape>, i:int, word: Seq<char>)
        requires
            0 <= i < parts.len(),
            forall|t:Seq<char>| #[trigger] matches(parts[i],t) ==> occurs(word,t),
        ensures
            forall|text:Seq<char>| #[trigger] matches(Shape::Concat(parts),text) ==> occurs(word,text),
    {
        assert forall|text:Seq<char>| #[trigger] matches(Shape::Concat(parts),text)
            implies occurs(word,text) by {
            let pieces=choose|pieces:Seq<Seq<char>>| {
                &&& #[trigger] pieces.flatten()==text
                &&& pieces.len()==parts.len()
                &&& forall|j:int| 0 <= j < parts.len() ==> matches(#[trigger] parts[j],pieces[j])
            };
            inner_piece(pieces,i);
            assert(matches(parts[i],pieces[i]));
            occurs_within(word,pieces[i],text);
        }
    }

    proof fn lift_repeat(body:Box<Shape>, word:Seq<char>)
        requires forall|t:Seq<char>| #[trigger] matches(*body,t) ==> occurs(word,t),
        ensures forall|t:Seq<char>| #[trigger] matches(Shape::AtLeastOnce(body),t) ==> occurs(word,t),
    {
        assert forall|text:Seq<char>| #[trigger] matches(Shape::AtLeastOnce(body),text)
            implies occurs(word,text) by {
            let pieces=choose|pieces:Seq<Seq<char>>| {
                &&& #[trigger] pieces.flatten()==text
                &&& pieces.len() >= 1
                &&& forall|j:int| 0 <= j < pieces.len() ==> matches(*body,#[trigger] pieces[j])
            };
            inner_piece(pieces,0);
            assert(matches(*body,pieces[0]));
            occurs_within(word,pieces[0],text);
        }
    }

    proof fn empty_word(word:Seq<char>)
        requires word.len()==0,
        ensures forall|t:Seq<char>| #[trigger] occurs(word,t),
    {
        assert forall|t:Seq<char>| #[trigger] occurs(word,t) by {
            occurs_at(word,t,0);
        }
    }
}

/// Choose the longest literal required by concatenation and nonempty
/// repetition. Alternatives need not share any nonempty literal.
#[cfg_attr(verus_only, verus_spec(word =>
    ensures forall|text:Seq<char>| #[trigger] matches(*shape,text) ==> occurs(word@,text),
    decreases shape,
))]
pub fn required_literal(shape: &Shape) -> &[char] {
    let empty: &[char] = &[];
    proof! {empty_word(empty@);}
    match shape {
        Shape::Literal(text) => {
            proof! {occurs_at(text@,text@,0);}
            text.as_slice()
        }
        Shape::Opaque | Shape::Alternate(_) => empty,
        Shape::AtLeastOnce(body) => {
            let word = required_literal(body);
            proof! {lift_repeat(*body,word@);}
            word
        }
        Shape::Concat(parts) => {
            let mut word = empty;
            let mut i = 0;
            #[cfg_attr(verus_only, verus_spec(
                invariant
                    *shape matches Shape::Concat(all) && *parts == all,
                    i <= parts.len(),
                    forall|text:Seq<char>| #[trigger] matches(*shape,text) ==> occurs(word@,text),
                decreases parts.len() - i,
            ))]
            while i < parts.len() {
                let next = required_literal(&parts[i]);
                if next.len() >= word.len() {
                    proof! { lift_component(*parts,i as int,next@); }
                    word = next;
                }
                i += 1;
            }
            word
        }
    }
}
