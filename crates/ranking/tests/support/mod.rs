//! Differential inputs shared by the property test and byte-level fuzzer.
use std::{collections::BTreeMap, path::PathBuf, sync::OnceLock};

use repo_reaper_index::{IndexMode, InvertedIndex};
use repo_reaper_query::AnalyzedQuery;
use repo_reaper_ranking::{RankingAlgo, RankingAlgorithm};
use repo_reaper_tokenizer::Config;
use rust_stemmers::{Algorithm, Stemmer};

const QUERIES: &[&str] = &[
    "decode",
    "decodeToken",
    "decode token",
    "lib/0/token.z",
    "tests for decodeToken",
    "explain the retry in the docs",
    "failed to decode\nlib/0/token.z:1",
    "cannot decode\nexpected `decodeToken`",
    "\"decode token\"",
    "\"token token\"",
    "\"decode token retry\"",
    "token \"retry queue\" \"decode token\"",
    "設定",
    "missing",
];

pub fn check(kind: u8, limit: usize, files: &[u8]) {
    static CONFIG: OnceLock<Config> = OnceLock::new();
    let config = CONFIG.get_or_init(|| Config {
        n_grams: 1,
        stemmer: Stemmer::create(Algorithm::English),
        stop_words: Default::default(),
    });
    let sources = files
        .iter()
        .enumerate()
        .map(|(i, &pattern)| {
            let folder = ["lib", "tests", "vendor", "docs"][usize::from(pattern >> 6)];
            let name =
                ["token.z", "decode.z", "設定.z", "README.md"][usize::from(pattern >> 4 & 3)];
            let body = [
                "decode",
                "decodeToken",
                "decode token",
                "retry queue",
                "token token token",
                "設定 decode token retry",
                "other",
                "decode token decode token",
            ][usize::from(pattern & 7)];
            let mut spans = vec![body];
            if pattern & 8 != 0 {
                spans.push("token decode retry queue");
            }
            (PathBuf::from(format!("{folder}/{i}/{name}")), spans)
        })
        .collect::<BTreeMap<_, _>>();
    let mut index = InvertedIndex::from_documents(&[]);
    index.add_regions(&sources, config, IndexMode::Lexical, None);
    let query = AnalyzedQuery::new_code_search(QUERIES[usize::from(kind) % QUERIES.len()], config);
    let ranker = RankingAlgo::Code;
    let mut full = ranker.score(&index, &query).0;
    for row in &mut full {
        let id = index.doc_id(&row.doc_path).unwrap();
        row.score += index.document(id).unwrap().quality_signals.prior_score();
    }
    full.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.doc_path.cmp(&b.doc_path))
    });
    for k in [1, limit] {
        let actual = ranker.rank(&index, &query, k);
        let n = k.min(full.len());
        assert_eq!(actual.is_none(), n == 0);
        if let Some(actual) = actual {
            assert_eq!(actual.0.len(), n);
            for (result, expected) in actual.0.iter().zip(&full) {
                assert_eq!(result.doc_path, expected.doc_path);
                assert_eq!(result.score.to_bits(), expected.score.to_bits());
            }
        }
    }
}
