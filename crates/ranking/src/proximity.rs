mod pair;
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
    phrases: Vec<Vec<P>>,
}

#[derive(Default)]
pub(crate) struct Scratch<'a> {
    documents: Vec<&'a TermDocument>,
    cursors: Vec<Cursor<'a>>,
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
    let phrases = query
        .phrases()
        .iter()
        .filter(|p| p.terms.len() >= 2 && config.phrase_boost != 0.0)
        .filter_map(|p| p.terms.iter().map(|term| index.postings(term)).collect())
        .collect();
    Prepared { terms, phrases }
}

impl<P: PostingList> Prepared<P> {
    /// The lists remain in phrase order, including repeated terms.
    pub(crate) fn single_phrase(&self) -> Option<&[P]> {
        match self.phrases.as_slice() {
            [lists] if self.terms.is_empty() => Some(lists),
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
        for lists in &self.phrases {
            hits = hits.saturating_add(scratch.phrase_count::<LIMIT>(lists, id));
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
        let phrases = self
            .phrases
            .iter()
            .map(|lists| {
                scratch.phrase_count::<{ usize::MAX }>(lists, doc_id) as f64 * config.phrase_boost
            })
            .sum::<f64>();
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
    use repo_reaper_index::PositionList;
    use repo_reaper_search_kernel::Cursor;

    use super::count_aligned;

    quickcheck::quickcheck! {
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
