//! Two little-endian bytes select the case, limit, ranker and size. Up to
//! seven one-byte edits follow, then a little-endian u64 seed. Missing bytes
//! are zero, so an omitted edit sequence replaces the first file.
#![no_main]

use std::{collections::BTreeMap, convert::Infallible, path::PathBuf, sync::LazyLock};

use libfuzzer_sys::fuzz_target;
use repo_reaper_corpus::IndexCorpusDocument;
use repo_reaper_index::InvertedIndex;
use repo_reaper_query::AnalyzedQuery;
use repo_reaper_ranking::{RankingAlgo, RankingAlgorithm, Scored};
use repo_reaper_reader::IndexMode;
use repo_reaper_tokenizer::Config;
use repo_reaper_workload::synthetic::{MIN_BYTES, generate};
use rust_stemmers::{Algorithm, Stemmer};

static CONFIG: LazyLock<Config> = LazyLock::new(|| Config {
    n_grams: 1,
    stemmer: Stemmer::create(Algorithm::English),
    stop_words: Default::default(),
});

fn rebuild(files: &BTreeMap<PathBuf, &str>, mode: IndexMode) -> InvertedIndex {
    InvertedIndex::try_from_paths(
        files.keys().cloned().collect(),
        |path| Ok::<_, Infallible>(files[path].to_owned()),
        &CONFIG,
        mode,
        None,
    )
    .unwrap()
}

fn scores(Scored(rows): Scored) -> Vec<(PathBuf, u64)> {
    rows.into_iter()
        .map(|row| (row.doc_path, row.score.to_bits()))
        .collect()
}

fn compare(
    live: &InvertedIndex,
    fresh: &InvertedIndex,
    ranker: &RankingAlgo,
    query: &AnalyzedQuery,
    limit: usize,
) {
    assert_eq!(live.num_docs(), fresh.num_docs());
    assert_eq!(live.total_token_count(), fresh.total_token_count());
    assert_eq!(live.vocabulary_size(), fresh.vocabulary_size());
    for (term, postings) in fresh.postings_iter() {
        assert_eq!(live.doc_freq(term), postings.len(), "{term:?}");
    }

    // Reassigned IDs can change the encounter order of raw scores.
    // Ranked results must agree in order, including ties.
    let raw = |index: &InvertedIndex| {
        let mut rows = scores(ranker.score(index, query));
        rows.sort_unstable();
        rows
    };
    let ranked = |index: &InvertedIndex| ranker.rank(index, query, limit).map(scores);
    assert_eq!(raw(live), raw(fresh));
    assert_eq!(ranked(live), ranked(fresh));
}

fuzz_target!(|input: &[u8]| {
    let mut bytes = [0; 17];
    let len = input.len().min(bytes.len());
    bytes[..len].copy_from_slice(&input[..len]);
    let id = u16::from_le_bytes([bytes[0], bytes[1] & 3]);
    let limit = 1 + usize::from(bytes[1] >> 2 & 7);
    let ranker = if bytes[1] & 32 == 0 {
        RankingAlgo::Code
    } else {
        RankingAlgo::BM25Proximity(Default::default(), Default::default())
    };
    let seed = u64::from_le_bytes(bytes[9..].try_into().unwrap());
    let case = generate(seed, u64::from(id), MIN_BYTES << (bytes[1] >> 6));
    let query = AnalyzedQuery::new_code_search(&case.query, &CONFIG);
    let mode = ranker.index_mode();
    let mut files: BTreeMap<_, _> = case
        .files
        .iter()
        .map(|file| (PathBuf::from(&file.path), file.content.as_str()))
        .collect();
    let mut live = rebuild(&files, mode);
    // Exercise both resident and one-off edits with the same oracle.
    if seed >> 63 != 0 {
        live.prepare_updates();
    }
    for &edit in &bytes[2..len.clamp(3, 9)] {
        let slot = usize::from(edit >> 3) % case.files.len();
        let file = &case.files[slot];
        // The same edits can target a new path, including after its deletion.
        let path = if edit & 4 == 0 {
            PathBuf::from(&file.path)
        } else {
            PathBuf::from("new").join(&file.path)
        };
        let content = match edit & 3 {
            0 => Some(&case.files[(slot + 1) % case.files.len()].content),
            1 => None,
            2 => Some(&file.content),
            _ => Some(&case.literal),
        };
        if let Some(content) = content {
            files.insert(path.clone(), content);
            let doc = IndexCorpusDocument {
                path,
                content: content.clone(),
                file_size_bytes: content.len() as u64,
            };
            live.replace_batch(&[], vec![doc], &CONFIG, mode);
        } else {
            files.remove(&path);
            live.remove_document(&path);
        }

        let fresh = rebuild(&files, mode);
        compare(&live, &fresh, &ranker, &query, limit);
    }
});
