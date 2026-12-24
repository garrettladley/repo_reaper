//! Select scoring parameters once per file query. All values are hundredths.

#[cfg(verus_only)]
use vstd::prelude::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CodeWeights {
    pub base: u8,
    pub length: u8,
    pub identifier: u8,
    pub declaration: u8,
}

/// Only unstructured lists of two or three distinct words receive weaker
/// length normalization. A declaration request adds weight to symbol fields.
#[inline]
#[cfg_attr(verus_only, verus_spec(w =>
    ensures
        w.base + w.length == 100,
        0 < w.length <= 18,
        w.identifier >= 100,
        if 2 <= words <= 3 && !multiline && !structured {
            &&& w.length == 6
            &&& w.identifier == 120
            &&& w.declaration == (if declaration && words == 2 { 140u8 } else { 70u8 })
        } else {
            w.length == 18 && w.identifier == 190 && w.declaration == 70
        },
))]
pub fn code_weights(
    words: usize,
    multiline: bool,
    structured: bool,
    declaration: bool,
) -> CodeWeights {
    if multiline || structured || !matches!(words, 2 | 3) {
        return CodeWeights {
            base: 82,
            length: 18,
            identifier: 190,
            declaration: 70,
        };
    }
    CodeWeights {
        base: 94,
        length: 6,
        identifier: 120,
        declaration: if declaration && words == 2 { 140 } else { 70 },
    }
}

/// A field's positions are in ascending order. If any is among the
/// opening 32 tokens, so is the first one.
#[inline]
#[cfg_attr(verus_only, verus_spec(found =>
    ensures
        found == (first < 32),
        forall|ps:Seq<u32>| ps.len() > 0 && #[trigger] ps[0] == first
            && (forall|i:int| 0 <= i < ps.len() ==> first <= #[trigger] ps[i])
            ==> (found <==> exists|i:int| 0 <= i < ps.len() && #[trigger] ps[i] < 32),
))]
pub fn in_lead(first: u32) -> bool {
    first < 32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_plain_lists_use_the_short_query_parameters() {
        for words in [0, 1, 2, 3, 4, usize::MAX] {
            for bits in 0..8 {
                let w = code_weights(words, bits & 1 != 0, bits & 2 != 0, bits & 4 != 0);
                let list = bits & 3 == 0 && matches!(words, 2 | 3);
                assert_eq!(w.base + w.length, 100);
                assert_eq!(w.length, if list { 6 } else { 18 });
                assert_eq!(w.identifier, if list { 120 } else { 190 });
                assert_eq!(
                    w.declaration,
                    if bits == 4 && words == 2 { 140 } else { 70 }
                );
            }
        }
    }
}
