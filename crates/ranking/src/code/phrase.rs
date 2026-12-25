//! Keep a capped hit count per score until the top-k cutoff is known.

use repo_reaper_postings::PostingList;
use repo_reaper_types::DocId;

use super::PHRASE_LIMIT;
use crate::{
    accumulator::Slots,
    proximity::{Prepared, Scratch, count_pair},
};

pub(super) fn collect<P: PostingList>(
    raw: &[(DocId, f64)],
    slots: &Slots,
    prepared: &Prepared<P>,
) -> Vec<u8> {
    // Keep hits aligned with raw scores. Metadata can be missing, so
    // filtering by it before the slot lookup would move later entries.
    const { assert!(PHRASE_LIMIT <= u8::MAX as usize) }
    let mut hits = vec![0_u8; raw.len()];
    let phrase = prepared.single_phrase();
    if let Some([a, b]) = phrase
        && a.len().min(b.len()) <= raw.len()
    {
        a.for_each_common(b, |id, left, right| {
            let count = count_pair::<PHRASE_LIMIT>(left, right);
            if count > 0
                && let Some(hit) = slots.get_mut(id, &mut hits)
            {
                *hit = count as u8;
            }
        });
    } else if !prepared.is_empty() {
        let mut scratch = Scratch::default();
        let mut count = |id| prepared.phrase_hits::<PHRASE_LIMIT>(id, &mut scratch) as u8;
        // A longer phrase must still occur in the shortest list.
        if let Some(pivot) = phrase.and_then(|lists| lists.iter().min_by_key(|list| list.len()))
            && pivot.len() < raw.len()
        {
            for (id, _) in pivot.iter() {
                if let Some(hit) = slots.get_mut(id, &mut hits) {
                    *hit = count(id);
                }
            }
        } else {
            for (&(id, _), hit) in raw.iter().zip(&mut hits) {
                *hit = count(id);
            }
        }
    }
    hits
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, path::PathBuf};

    use repo_reaper_index::InvertedIndex;
    use repo_reaper_query::AnalyzedQuery;
    use repo_reaper_reader::IndexMode;
    use repo_reaper_tokenizer::Config;
    use rust_stemmers::{Algorithm, Stemmer};

    use super::*;
    use crate::{ScoreAccumulator, code::phrase_config, proximity::prepare};

    quickcheck::quickcheck! {
        fn gathered_hits_match_token_windows(data: Vec<(u8,u8)>, variant: u8) -> bool {
            const WORDS: [&str; 3] = ["red", "blue", "green"];
            let config = Config {
                n_grams: 1,
                stemmer: Stemmer::create(Algorithm::English),
                stop_words: Default::default(),
            };
            let regions: BTreeMap<_,_> = data.iter().take(12).enumerate().map(|(i,&(a,b))| {
                let regions = [a,b].map(|mut code| {
                    (0..5).map(|_| {
                        let word = WORDS[usize::from(code % 3)];
                        code /= 3;
                        word
                    }).collect::<Vec<_>>().join(" ")
                });
                (PathBuf::from(format!("f{i}.z")), regions.to_vec())
            }).collect();
            let mut index = InvertedIndex::from_documents(&[]);
            index.add_regions(&regions, &config, IndexMode::Lexical, None);
            let phrases: &[&str] = match variant % 8 {
                0 => &["red blue"],
                1 => &["red red"],
                2 => &["blue green red"],
                3 => &["red blue","blue green","green red"],
                4 => &["red blue", "red blue"],
                5 => &["blue green", "red red", "blue green"],
                6 => &["red red red", "red pink", "red red red"],
                _ => &["red pink"],
            };
            let text = phrases.iter().map(|s| format!("\"{s}\"")).collect::<Vec<_>>().join(" ");
            let query = AnalyzedQuery::new_code_search(&text, &config);
            let prepared = prepare(&index, &query, &phrase_config(&query).unwrap());
            let mut scores = ScoreAccumulator::with_hint(regions.len(), if variant & 8 == 0 {0} else {regions.len()});
            let mut expected = Vec::new();
            for (i, (path, parts)) in regions.iter().rev().enumerate() {
                if variant & 16 == 0 && i % 3 == 1 { continue; }
                let id = index.doc_id(path).unwrap();
                scores.add(id, 1.0);
                let mut count = 0;
                for region in parts {
                    let words: Vec<_> = region.split(' ').collect();
                    for phrase in phrases {
                        let needle: Vec<_> = phrase.split(' ').collect();
                        count += words.windows(needle.len()).filter(|w| w == &needle).count();
                    }
                }
                expected.push(count.min(PHRASE_LIMIT) as u8);
            }
            let (raw, slots) = scores.into_parts();
            collect(&raw, &slots, &prepared) == expected
        }
    }
}
