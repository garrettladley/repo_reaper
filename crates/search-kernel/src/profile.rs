//! Select scoring parameters once per file query. All values are hundredths.

#[cfg(verus_only)]
use vstd::prelude::*;

/// Scoring parameters for one query over files, in hundredths.
///
/// ```
/// use repo_reaper_search_kernel::code_weights;
///
/// let weights = code_weights(5, false, false, false);
/// assert_eq!(weights.base + weights.length, 100);
/// // An identifier counts 1.9 times as much as a plain word.
/// assert_eq!(weights.identifier, 190);
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CodeWeights {
    /// Share of length normalization that ignores document length. `base + length` is 100.
    pub base: u8,
    /// Share of length normalization that scales with length relative to the average.
    pub length: u8,
    /// Multiplier for query terms that name an identifier, at least 100.
    pub identifier: u8,
    /// Weight of the symbol fields.
    pub declaration: u8,
}

/// Selects the scoring parameters for a query with `words` distinct words.
///
/// Only unstructured lists of two or three distinct words receive weaker length
/// normalization. `multiline` means the query has a body below its title. `structured`
/// means it has paths, quotes or similar hints. Either one selects the default profile.
/// A `declaration` request adds weight to symbol fields, but only for two-word lists.
///
/// ```
/// use repo_reaper_search_kernel::code_weights;
///
/// let long = code_weights(6, false, false, false);
/// assert_eq!((long.length, long.declaration), (18, 70));
///
/// let short = code_weights(2, false, false, true);
/// assert_eq!((short.length, short.declaration), (6, 140));
///
/// // Structure takes precedence over the word count.
/// assert_eq!(code_weights(2, false, true, true), long);
/// ```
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

/// Returns whether a field's first position is among its opening 32 tokens.
///
/// Positions are 0-based and ascending. If any is in the opening, so is the first one,
/// so no other position needs checking.
///
/// ```
/// use repo_reaper_search_kernel::in_lead;
///
/// assert!(in_lead(31));
/// assert!(!in_lead(32));
/// ```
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
