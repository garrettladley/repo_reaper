mod pair;

use std::{collections::BTreeMap, iter::repeat_n};

pub(crate) use pair::ranked_pair;
use repo_reaper_index::{PostingList, RankedIndexReader, TermDocument};
use repo_reaper_query::{AnalyzedQuery, QueryPhrase};
use repo_reaper_search_kernel::{Cursor, minimum_span};
use repo_reaper_types::{DocId, DocumentField};

#[derive(Debug, Clone, PartialEq)]
pub struct ProximityConfig {
    pub window: u32,
    pub phrase_boost: f64,
    pub proximity_boost: f64,
}

impl Default for ProximityConfig {
    fn default() -> Self {
        Self {
            window: repo_reaper_search_kernel::REGION_GAP,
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
    let mut terms = if query.len() < 2 || config.window == 0 || config.proximity_boost == 0.0 {
        Vec::new()
    } else {
        query
            .terms()
            .map(|(term, _)| index.postings(term))
            .collect::<Option<Vec<_>>>()
            .unwrap_or_default()
    };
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
        let proximity = if scratch.content()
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
    fn content(&mut self) -> bool {
        self.cursors.clear();
        for &doc in &self.documents {
            let Some(positions) = doc.field_positions(DocumentField::Content) else {
                return false;
            };
            self.cursors.push(Cursor::from_slice(positions));
        }
        true
    }

    fn phrase_count<const LIMIT: usize>(
        &mut self,
        lists: &'a [impl PostingList],
        doc_id: DocId,
    ) -> usize {
        if lists.len() < 2 || !self.find(lists, doc_id) {
            return 0;
        }
        if self.content() {
            count_aligned::<LIMIT>(&mut self.cursors)
        } else {
            0
        }
    }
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

pub fn positional_bonus(
    index: &impl RankedIndexReader,
    query: &AnalyzedQuery,
    doc_id: DocId,
    config: &ProximityConfig,
) -> f64 {
    prepare(index, query, config).bonus(doc_id, config, &mut Scratch::default())
}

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

    use repo_reaper_index::{IndexMode, InvertedIndex, PositionList};
    use repo_reaper_query::AnalyzedQuery;
    use repo_reaper_search_kernel::Cursor;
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

    quickcheck::quickcheck! {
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
