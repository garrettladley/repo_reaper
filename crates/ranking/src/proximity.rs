//! Bonuses for query terms that occur close together or as a quoted phrase.
//!
//! Only positions in [`DocumentField::Content`] count, so the index must store fields. An index built in
//! [`IndexMode::Plain`](repo_reaper_reader::IndexMode::Plain) never earns a bonus.
//!
//! ```
//! # use std::{convert::Infallible, path::Path};
//! # use repo_reaper_index::InvertedIndex;
//! # use repo_reaper_query::AnalyzedQuery;
//! # use repo_reaper_reader::IndexMode;
//! # use repo_reaper_tokenizer::Config;
//! # use rust_stemmers::{Algorithm, Stemmer};
//! # let config = Config {
//! #     n_grams: 1,
//! #     stemmer: Stemmer::create(Algorithm::English),
//! #     stop_words: Default::default(),
//! # };
//! # let build_index = |files: &[(&str, &str)], mode| {
//! #     let paths = files.iter().map(|(path, _)| path.into()).collect();
//! #     let read = |path: &Path| {
//! #         let file = files.iter().find(|(name, _)| Path::new(name) == path);
//! #         Ok::<_, Infallible>(file.unwrap().1.to_owned())
//! #     };
//! #     let Ok(index) = InvertedIndex::try_from_paths(paths, read, &config, mode, None);
//! #     index
//! # };
//! use repo_reaper_ranking::proximity::{ProximityConfig, positional_bonus};
//!
//! let index = build_index(
//!     &[("near.txt", "red blue"), ("far.txt", "red one two three blue")],
//!     IndexMode::Ranked,
//! );
//! let query = AnalyzedQuery::new_code_search("red blue", &config);
//! let bonus = |path: &str| {
//!     let id = index.doc_id(Path::new(path)).unwrap();
//!     positional_bonus(&index, &query, id, &ProximityConfig::default())
//! };
//! assert!(bonus("near.txt") > bonus("far.txt"));
//! ```

mod pair;

use std::{collections::BTreeMap, iter::repeat_n};

pub(crate) use pair::ranked_pair;
use repo_reaper_position_kernel::{Cursor, PositionSlice, minimum_span};
use repo_reaper_postings::{PostingList, TermDocument};
use repo_reaper_query::{AnalyzedQuery, QueryPhrase};
use repo_reaper_reader::RankedIndexReader;
use repo_reaper_types::{DocId, DocumentField};

/// Bonuses for query terms that occur near each other in a document's content.
///
/// Defaults to a window of 8 tokens, a phrase boost of 2.0 and a proximity boost of 0.75.
///
/// ```
/// use repo_reaper_ranking::ProximityConfig;
///
/// // Reward quoted phrases only.
/// let config = ProximityConfig { proximity_boost: 0.0, ..Default::default() };
/// assert_eq!(config.window, 8);
/// assert_eq!(config.phrase_boost, 2.0);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ProximityConfig {
    /// Greatest distance in tokens between the first and last term that still earns a proximity bonus.
    /// Adjacent words are 1 apart. Zero turns the proximity bonus off.
    pub window: u32,
    /// Bonus for each occurrence of a quoted phrase.
    pub phrase_boost: f64,
    /// Bonus when two different terms are adjacent. It falls linearly to `proximity_boost / window` at the
    /// edge of the window.
    pub proximity_boost: f64,
}

impl Default for ProximityConfig {
    fn default() -> Self {
        Self {
            window: repo_reaper_position_kernel::REGION_GAP,
            phrase_boost: 2.0,
            proximity_boost: 0.75,
        }
    }
}

impl ProximityConfig {
    #[inline]
    fn distance_bonus(&self, span: u32) -> f64 {
        if span <= self.window {
            self.proximity_boost * (f64::from(self.window - span) + 1.0) / f64::from(self.window)
        } else {
            0.0
        }
    }
}

/// Resolve the query once. This also keeps owned lists alive for disk-backed readers.
pub(crate) struct Prepared<P> {
    terms: Vec<P>,
    phrases: Vec<Phrase<P>>,
    // If empty, each resolved phrase occurs once or there is a single run.
    // Otherwise each element is the slot of a phrase in the original order.
    order: Vec<usize>,
}

struct Phrase<P> {
    lists: Vec<P>,
    copies: usize,
}

#[derive(Default)]
pub(crate) struct Scratch<'a> {
    documents: Vec<&'a TermDocument>,
    cursors: Vec<Cursor<'a>>,
    bonuses: Vec<f64>,
}

// Avoid allocating a table for a query full of distinct phrases. Probe
// for cycles with one anchor reset at powers of two. Missing a repeat
// here merely leaves the corresponding scans independent.
fn recurring(phrases: &[QueryPhrase]) -> bool {
    let mut anchor = 0;
    for (i, phrase) in phrases.iter().enumerate().skip(1) {
        if phrase.terms == phrases[anchor].terms {
            return true;
        }
        if i.is_power_of_two() {
            anchor = i;
        }
    }
    false
}

pub(crate) fn prepare<'a, I: RankedIndexReader>(
    index: &'a I,
    query: &AnalyzedQuery,
    config: &ProximityConfig,
) -> Prepared<I::Postings<'a>> {
    prepare_resolved(index, query, config, window_terms(index, query, config))
}

/// In query order for BM25. A missing list rules out the entire window.
pub(crate) fn window_terms<'a, I: RankedIndexReader>(
    index: &'a I,
    query: &AnalyzedQuery,
    config: &ProximityConfig,
) -> Vec<I::Postings<'a>> {
    if query.len() < 2 || config.window == 0 || config.proximity_boost == 0.0 {
        Vec::new()
    } else {
        query
            .terms()
            .map(|(term, _)| index.postings(term))
            .collect::<Option<Vec<_>>>()
            .unwrap_or_default()
    }
}

pub(crate) fn prepare_resolved<'a, I: RankedIndexReader>(
    index: &'a I,
    query: &AnalyzedQuery,
    config: &ProximityConfig,
    mut terms: Vec<I::Postings<'a>>,
) -> Prepared<I::Postings<'a>> {
    // An absent term rules out the entire window. Check rarer lists first.
    terms.sort_unstable_by_key(PostingList::len);
    let mut prepared = Prepared {
        terms,
        phrases: Vec::new(),
        order: Vec::new(),
    };
    if config.phrase_boost == 0.0 {
        return prepared;
    }
    let phrases = query.phrases();
    let resolve = |p: &QueryPhrase| {
        if p.terms.len() < 2 {
            return None;
        }
        p.terms
            .iter()
            .map(|t| index.postings(t))
            .collect::<Option<Vec<_>>>()
    };
    // One run needs no table or order vector, even with many copies.
    if let Some((first, rest)) = phrases.split_first()
        && rest.iter().all(|p| p.terms == first.terms)
    {
        if let Some(lists) = resolve(first) {
            prepared.phrases.push(Phrase {
                lists,
                copies: phrases.len(),
            });
        }
    } else if phrases.len() < query.len() || !recurring(phrases) {
        // Sparse queries with many distinct terms rarely reuse a list.
        prepared.phrases = phrases
            .iter()
            .filter_map(|p| {
                Some(Phrase {
                    lists: resolve(p)?,
                    copies: 1,
                })
            })
            .collect();
    } else {
        // A phrase is identified by its ordered terms. Cache misses as well.
        let mut seen = BTreeMap::new();
        for run in phrases.chunk_by(|a, b| a.terms == b.terms) {
            let slot = seen.entry(&run[0].terms).or_insert_with(|| {
                let lists = resolve(&run[0])?;
                let id = prepared.phrases.len();
                prepared.phrases.push(Phrase { lists, copies: 0 });
                Some(id)
            });
            if let Some(i) = *slot {
                prepared.phrases[i].copies += run.len();
                prepared.order.extend(repeat_n(i, run.len()));
            }
        }
    }
    prepared
}

impl<P: PostingList> Prepared<P> {
    /// The lists remain in phrase order, including repeated terms.
    pub(crate) fn single_phrase(&self) -> Option<&[P]> {
        match self.phrases.as_slice() {
            [phrase] if phrase.copies == 1 && self.terms.is_empty() => Some(&phrase.lists),
            _ => None,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.terms.is_empty() && self.phrases.is_empty()
    }

    /// Code ranking caps the total credit across all phrases. Stop at that
    /// many occurrences even if one phrase repeats throughout a file.
    pub(crate) fn phrase_hits<'a, const LIMIT: usize>(
        &'a self,
        id: DocId,
        scratch: &mut Scratch<'a>,
    ) -> usize {
        let mut hits = 0_usize;
        for phrase in &self.phrases {
            let count = scratch.phrase_count::<LIMIT>(&phrase.lists, id);
            hits = hits.saturating_add(count.saturating_mul(phrase.copies));
            if hits >= LIMIT {
                return LIMIT;
            }
        }
        hits
    }

    pub fn bonus<'a>(
        &'a self,
        doc_id: DocId,
        config: &ProximityConfig,
        scratch: &mut Scratch<'a>,
    ) -> f64 {
        // Repeat the addition in the original order. Multiplying a bonus by
        // its frequency can change the final score and the top-k cutoff.
        let bonus = |p: &'a Phrase<P>, scratch: &mut Scratch<'a>| {
            let hits = scratch.phrase_count::<{ usize::MAX }>(&p.lists, doc_id);
            hits as f64 * config.phrase_boost
        };
        let phrases: f64 = if !self.order.is_empty() {
            scratch.bonuses.clear();
            for p in &self.phrases {
                let credit = bonus(p, scratch);
                scratch.bonuses.push(credit);
            }
            self.order.iter().map(|&slot| scratch.bonuses[slot]).sum()
        } else if let [p] = self.phrases.as_slice()
            && p.copies > 1
        {
            repeat_n(bonus(p, scratch), p.copies).sum()
        } else {
            self.phrases.iter().map(|p| bonus(p, scratch)).sum()
        };
        if self.terms.is_empty() || !scratch.find(&self.terms, doc_id) {
            return phrases;
        }
        let proximity = if scratch.content(config.window)
            && let Some(span) = minimum_span(&mut scratch.cursors)
        {
            config.distance_bonus(span)
        } else {
            0.0
        };
        phrases + proximity
    }
}

impl<'a> Scratch<'a> {
    fn find(&mut self, lists: &'a [impl PostingList], doc_id: DocId) -> bool {
        self.documents.clear();
        for list in lists {
            let Some(doc) = list.get(doc_id) else {
                return false;
            };
            self.documents.push(doc);
        }
        true
    }

    // Only the complete token stream preserves document adjacency. Fragments
    // can duplicate a source occurrence or join terms from distant lines.
    #[inline]
    fn content(&mut self, window: u32) -> bool {
        let rows = self
            .documents
            .iter()
            .map(|doc| doc.field_positions(DocumentField::Content));
        prepare_cursors(rows, window, &mut self.cursors)
    }

    fn phrase_count<const LIMIT: usize>(
        &mut self,
        lists: &'a [impl PostingList],
        doc_id: DocId,
    ) -> usize {
        if lists.len() < 2 || !self.find(lists, doc_id) {
            return 0;
        }
        // A phrase can be longer than the proximity window.
        if self.content(u32::MAX) {
            count_aligned::<LIMIT>(&mut self.cursors)
        } else {
            0
        }
    }
}

#[inline]
fn prepare_cursors<'a>(
    rows: impl Iterator<Item = Option<PositionSlice<'a>>>,
    window: u32,
    cursors: &mut Vec<Cursor<'a>>,
) -> bool {
    cursors.clear();
    let mut latest = 0;
    let mut limit = u32::MAX;
    for positions in rows {
        let Some(positions) = positions else {
            return false;
        };
        // A covering interval ends at or after every first occurrence.
        // A singleton forces it to end within one window of that position.
        latest = latest.max(positions.first());
        if positions.gap_count() == 0 {
            limit = limit.min(positions.first().saturating_add(window));
        }
        if latest > limit {
            return false;
        }
        cursors.push(Cursor::from_slice(positions));
    }
    // A position below this floor cannot share a qualifying interval
    // with the latest first occurrence. A seek may overshoot and still
    // keep the best interval, so check the new position for exhaustion.
    if latest > window {
        let start = latest - window;
        for cursor in cursors {
            cursor.seek(start);
            if cursor.position() < start {
                return false;
            }
        }
    }
    true
}

#[inline]
pub(crate) fn count_pair<const LIMIT: usize>(left: &TermDocument, right: &TermDocument) -> usize {
    let Some(a) = left.field_positions(DocumentField::Content) else {
        return 0;
    };
    let Some(b) = right.field_positions(DocumentField::Content) else {
        return 0;
    };
    count_aligned::<LIMIT>(&mut [Cursor::from_slice(a), Cursor::from_slice(b)])
}

#[inline]
fn count_aligned<const LIMIT: usize>(cursors: &mut [Cursor<'_>]) -> usize {
    let Some((first, others)) = cursors.split_first_mut() else {
        return 0;
    };
    let mut matches = 0;
    if LIMIT == 0 {
        return 0;
    }
    loop {
        let mut expected = first.position();
        let mut aligned = true;
        for cursor in others.iter_mut() {
            let Some(next) = expected.checked_add(1) else {
                return matches;
            };
            expected = next;
            if !cursor.seek(expected) {
                if cursor.position() < expected {
                    return matches;
                }
                aligned = false;
                break;
            }
        }
        matches += usize::from(aligned);
        if matches == LIMIT || !first.advance() {
            return matches;
        }
    }
}

/// Returns the bonus one document earns from quoted phrases and nearby query terms.
///
/// Each occurrence of a quoted phrase adds `phrase_boost`. If the query has at least two distinct terms
/// and the document contains all of them, the narrowest span covering them adds up to `proximity_boost`
/// once. Returns 0.0 if nothing qualifies or the index stores no positions.
///
/// ```
/// # use std::{convert::Infallible, path::Path};
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_query::AnalyzedQuery;
/// # use repo_reaper_reader::IndexMode;
/// # use repo_reaper_tokenizer::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
/// # let build_index = |files: &[(&str, &str)], mode| {
/// #     let paths = files.iter().map(|(path, _)| path.into()).collect();
/// #     let read = |path: &Path| {
/// #         let file = files.iter().find(|(name, _)| Path::new(name) == path);
/// #         Ok::<_, Infallible>(file.unwrap().1.to_owned())
/// #     };
/// #     let Ok(index) = InvertedIndex::try_from_paths(paths, read, &config, mode, None);
/// #     index
/// # };
/// use repo_reaper_ranking::{ProximityConfig, proximity::positional_bonus};
///
/// let index = build_index(
///     &[("near.txt", "red blue"), ("far.txt", "red one two three blue")],
///     IndexMode::Ranked,
/// );
/// let bonus = |query: &str, path: &str| {
///     let query = AnalyzedQuery::new_code_search(query, &config);
///     let id = index.doc_id(Path::new(path)).unwrap();
///     positional_bonus(&index, &query, id, &ProximityConfig::default())
/// };
/// assert_eq!(bonus("red blue", "near.txt"), 0.75);
/// assert_eq!(bonus("red blue", "far.txt"), 0.75 * 5.0 / 8.0); // 4 apart in a window of 8
/// assert_eq!(bonus("\"red blue\"", "near.txt"), 2.0 + 0.75);
/// ```
pub fn positional_bonus(
    index: &impl RankedIndexReader,
    query: &AnalyzedQuery,
    doc_id: DocId,
    config: &ProximityConfig,
) -> f64 {
    prepare(index, query, config).bonus(doc_id, config, &mut Scratch::default())
}

/// Returns how often the phrase's terms occur consecutively and in order in the document's content.
///
/// Occurrences may overlap. Returns 0 for a phrase of fewer than two terms, or if the index stores no
/// positions.
///
/// ```
/// # use std::{convert::Infallible, path::Path};
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_query::AnalyzedQuery;
/// # use repo_reaper_reader::IndexMode;
/// # use repo_reaper_tokenizer::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
/// # let build_index = |files: &[(&str, &str)], mode| {
/// #     let paths = files.iter().map(|(path, _)| path.into()).collect();
/// #     let read = |path: &Path| {
/// #         let file = files.iter().find(|(name, _)| Path::new(name) == path);
/// #         Ok::<_, Infallible>(file.unwrap().1.to_owned())
/// #     };
/// #     let Ok(index) = InvertedIndex::try_from_paths(paths, read, &config, mode, None);
/// #     index
/// # };
/// use repo_reaper_ranking::proximity::phrase_match_count;
///
/// let index = build_index(&[("a.txt", "red blue red blue"), ("b.txt", "blue red")], IndexMode::Ranked);
/// let query = AnalyzedQuery::new_code_search("\"red blue\"", &config);
/// let count = |path: &str| {
///     phrase_match_count(&index, index.doc_id(Path::new(path)).unwrap(), &query.phrases()[0])
/// };
/// assert_eq!(count("a.txt"), 2);
/// assert_eq!(count("b.txt"), 0); // wrong order
/// ```
pub fn phrase_match_count(
    index: &impl RankedIndexReader,
    doc_id: DocId,
    phrase: &QueryPhrase,
) -> usize {
    let Some(lists) = phrase
        .terms
        .iter()
        .map(|term| index.postings(term))
        .collect::<Option<Vec<_>>>()
    else {
        return 0;
    };
    Scratch::default().phrase_count::<{ usize::MAX }>(&lists, doc_id)
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, path::Path};

    use repo_reaper_index::InvertedIndex;
    use repo_reaper_position_kernel::{Cursor, PositionList};
    use repo_reaper_query::AnalyzedQuery;
    use repo_reaper_reader::IndexMode;
    use repo_reaper_tokenizer::Config;
    use rust_stemmers::{Algorithm, Stemmer};

    use super::{ProximityConfig, Scratch, count_aligned, prepare};

    fn config() -> Config {
        Config {
            n_grams: 1,
            stemmer: Stemmer::create(Algorithm::English),
            stop_words: Default::default(),
        }
    }

    #[test]
    fn table_groups_equivalent_terms_and_preserves_order() {
        let config = config();
        let index = InvertedIndex::from_documents(&[("a.z", &[("red", 4), ("blue", 3)])]);
        let params = ProximityConfig::default();
        let single = AnalyzedQuery::new_code_search(&r#""red blue" "#.repeat(1024), &config);
        let run = prepare(&index, &single, &params);
        assert_eq!(run.phrases.len(), 1);
        assert_eq!(run.phrases[0].copies, 1024);
        assert!(run.order.is_empty());

        let text = r#""red red" "red blue" "red red" "blue red" "RED RED" "red pink" "red blue""#;
        let mixed = AnalyzedQuery::new_code_search(text, &config);
        let table = prepare(&index, &mixed, &params);
        assert_eq!(table.phrases.len(), 3);
        assert_eq!(table.order, [0, 1, 0, 2, 0, 1]);
        assert_eq!(
            table.phrases.iter().map(|p| p.copies).collect::<Vec<_>>(),
            [3, 2, 1]
        );
    }

    #[test]
    fn proximity_skips_only_positions_outside_every_scoring_window() {
        let config = config();
        let cases = [
            ("near.z", "red blue gold", 2, 1.0),
            ("edge.z", "red gray gray blue gold", 4, 0.0),
            ("late.z", "red red red gray gray gold blue red", 2, 0.0),
            (
                "far.z",
                "red blue gold gray gray gray red blue gold",
                2,
                2.0,
            ),
        ];
        let sources = cases
            .iter()
            .map(|(path, text, ..)| ((*path).into(), vec![*text]))
            .collect::<BTreeMap<_, _>>();
        let mut index = InvertedIndex::from_documents(&[]);
        index.add_regions(&sources, &config, IndexMode::Ranked, None);
        let query = AnalyzedQuery::new_code_search(r#""red blue gold""#, &config);
        for window in [0, 1, 2, 3, 4, 8, u32::MAX] {
            let params = ProximityConfig {
                window,
                phrase_boost: 0.13,
                proximity_boost: 0.75,
            };
            for (path, _, span, count) in cases {
                let id = index.doc_id(Path::new(path)).unwrap();
                let actual = super::positional_bonus(&index, &query, id, &params);
                let expected = count * params.phrase_boost + params.distance_bonus(span);
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "{path} window {window}"
                );
            }
        }
    }

    fn clipped_span(rows: &[Vec<u32>], window: u32) -> Option<u32> {
        let lists = rows
            .iter()
            .map(|row| PositionList::from_positions(row))
            .collect::<Vec<_>>();
        let mut cursors = Vec::new();
        let views = lists
            .iter()
            .map(|row| row.as_ref().map(PositionList::as_slice));
        if !super::prepare_cursors(views, window, &mut cursors) {
            return None;
        }
        super::minimum_span(&mut cursors).filter(|&span| span <= window)
    }

    #[test]
    fn strict_conflict_keeps_boundary_hits_and_seek_can_overshoot() {
        assert_eq!(clipped_span(&[vec![0, 6], vec![7], vec![4, 8]], 2), Some(2));
        assert_eq!(clipped_span(&[vec![0, 1], vec![7], vec![4, 8]], 2), None);
        let last = u32::MAX;
        let near_limit = [vec![last - 2], vec![1, last - 1], vec![last]];
        assert_eq!(clipped_span(&near_limit, 1), None);
        assert_eq!(clipped_span(&near_limit, 2), Some(2));
        assert_eq!(clipped_span(&near_limit, 3), Some(2));
        assert_eq!(clipped_span(&[vec![0], vec![last]], last), Some(last));
        assert_eq!(clipped_span(&[vec![last], vec![0, last]], 0), Some(0));
    }

    quickcheck::quickcheck! {
        fn bounded_spans_match_all_left_endpoints(input: Vec<Vec<u8>>, variant: u8) -> bool {
            let rows = input.iter().take(6).map(|raw| {
                let mut row = raw.iter().take(10).map(|&v| {
                    let x = u32::from(v % 32);
                    if v < 128 { x } else { u32::MAX - x }
                }).collect::<Vec<_>>();
                row.sort_unstable();
                row
            }).collect::<Vec<_>>();
            let window = if variant < 128 { u32::from(variant % 32) }
                else { u32::MAX - u32::from(variant % 32) };
            // Try each original occurrence as the left endpoint and find
            // the earliest covering right endpoint by scanning from scratch.
            let expected = rows.iter().flatten().filter_map(|&left| {
                let right = rows.iter().try_fold(left, |end, row| {
                    row.iter().find(|&&p| p >= left).map(|&p| end.max(p))
                })?;
                Some(right - left)
            }).min().filter(|&span| span <= window);
            clipped_span(&rows, window) == expected
        }

        fn copies_preserve_overlaps_and_score_bits(seq: Vec<u8>, variant: u8) -> bool {
            let config = config();
            let cases = ["red red", "blue red", "red red red", "red blue red", "red pink", "RED RED"];
            let phrases: Vec<_> = seq.iter().map(|&b| cases[usize::from(b) % cases.len()]).collect();
            let text = phrases.iter().map(|p| format!("\"{p}\"")).collect::<Vec<_>>().join(" ");
            let query = AnalyzedQuery::new_code_search(&text, &config);
            let files = [
                ("a.z", ["red red red red", "blue red blue red red"]),
                ("b.z", ["blue red blue", "red red red"]),
            ];
            let sources = files.iter().map(|(p, parts)| ((*p).into(), parts.to_vec())).collect::<BTreeMap<_,_>>();
            let mut index = InvertedIndex::from_documents(&[]);
            index.add_regions(&sources, &config, IndexMode::Lexical, None);
            let params = ProximityConfig {
                phrase_boost: [2.0, 0.13, -0.3, f64::from_bits(1)][usize::from(variant % 4)],
                proximity_boost: 0.0,
                ..Default::default()
            };
            let prepared = prepare(&index, &query, &params);
            let mut scratch = Scratch::default();
            files.into_iter().all(|(path, parts)| {
                let id = index.doc_id(Path::new(path)).unwrap();
                // Independent exhaustive sliding windows. A missing term has no list.
                let counts: Vec<usize> = phrases.iter().filter(|p| **p != "red pink").map(|phrase| {
                    let lower = phrase.to_ascii_lowercase();
                    let needle = lower.split(' ').collect::<Vec<_>>();
                    parts.iter().map(|part| {
                        let words = part.split(' ').collect::<Vec<_>>();
                        words.windows(needle.len()).filter(|w| *w == needle).count()
                    }).sum()
                }).collect();
                let expected: f64 = counts.iter().map(|&n| n as f64 * params.phrase_boost).sum();
                let actual = prepared.bonus(id, &params, &mut scratch);
                actual.to_bits() == expected.to_bits() &&
                    prepared.phrase_hits::<41>(id, &mut scratch) == counts.iter().sum::<usize>().min(41)
            })
        }

        fn aligned_matches_naive_phrase(rows: Vec<Vec<u8>>) -> bool {
            let rows: Vec<_> = rows.iter().take(6).filter(|r| !r.is_empty()).map(|r| {
                let mut row:Vec<_> = r.iter().map(|&v| if v==255 {u32::MAX} else {u32::from(v % 25)}).collect();
                row.sort_unstable();
                row
            }).collect();
            let encoded = rows.iter().map(|r| PositionList::from_positions(r).unwrap()).collect::<Vec<_>>();
            let mut cursors:Vec<_> = encoded.iter().map(Cursor::new).collect();
            let expected = rows.first().map_or(0, |first| first.iter().filter(|&&start| {
                rows.iter().enumerate().all(|(offset, row)| start.checked_add(offset as u32).is_some_and(|p|row.contains(&p)))
            }).count());
            let mut capped = cursors.clone();
            count_aligned::<{usize::MAX}>(&mut cursors) == expected
                && count_aligned::<2>(&mut capped) == expected.min(2)
        }
    }
}
