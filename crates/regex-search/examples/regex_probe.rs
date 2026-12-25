//! Measure index construction separately from candidate generation and verification.

use std::{env, hint::black_box, path::Path, time::Instant};

use repo_reaper_regex_search::{RegexSearchEngine, TrigramIndex};

fn main() {
    let mut args = env::args().skip(1);
    let root = args.next().expect("usage: regex_probe ROOT [LITERAL ...]");
    let start = Instant::now();
    let index = TrigramIndex::new(Path::new(&root));
    println!(
        "files={} build_us={}",
        index.num_docs(),
        start.elapsed().as_micros()
    );
    let engine = RegexSearchEngine::new(&root);
    for query in args {
        assert!(!query.is_empty());
        let start = Instant::now();
        let found = index.search_literal(black_box(&query));
        let indexed_us = start.elapsed().as_micros();

        let start = Instant::now();
        let reference = engine.search(&regex::escape(&query)).unwrap();
        let scan_us = start.elapsed().as_micros();
        assert_eq!(found.matches, reference);

        let start = Instant::now();
        let masked = index.experimental_masked_candidates_for_literal(&query);
        let masked_us = start.elapsed().as_micros();
        let start = Instant::now();
        let sparse = index.experimental_sparse_ngram_candidates_for_literal(&query);
        let sparse_us = start.elapsed().as_micros();
        for row in &reference {
            let id = index.doc_id(&row.path).unwrap();
            assert!(masked.contains(&id) && sparse.contains(&id));
        }
        println!(
            "literal={query:?} candidates={} masked={} sparse={} matches={} indexed_us={indexed_us} scan_us={scan_us} masked_us={masked_us} sparse_us={sparse_us}",
            found.candidate_count,
            masked.len(),
            sparse.len(),
            found.matches.len()
        );
    }
}
