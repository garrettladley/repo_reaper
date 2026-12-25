//! Replay a local evaluation fixture against one in-memory index. Score
//! each input once per iteration, preserving fixture order within a slice.

#![expect(
    missing_docs,
    reason = "`criterion_group!` expands to an undocumented function"
)]
use std::{collections::HashSet, env, fs, hint::black_box, time::Duration};

use criterion::{Criterion, SamplingMode, Throughput, criterion_group, criterion_main};
use repo_reaper_core::{
    config::Config,
    evaluation::{EvaluationCorpus, EvaluationData},
    index::{FileSystemIndexCorpus, InvertedIndex},
    ranking::RankingAlgo,
};
use rust_stemmers::{Algorithm, Stemmer};

fn replay(c: &mut Criterion) {
    let Some(path) = env::var_os("RR_REPLAY") else {
        eprintln!("Set RR_REPLAY to a local evaluation JSON file to benchmark ranking.");
        return;
    };
    let config = Config {
        n_grams: 1,
        stemmer: Stemmer::create(Algorithm::English),
        stop_words: stop_words::get(stop_words::LANGUAGE::English)
            .iter()
            .copied()
            .map(str::to_owned)
            .collect(),
    };
    let raw =
        serde_json::from_slice(&fs::read(path).expect("read RR_REPLAY")).expect("evaluation JSON");
    let data = EvaluationData::parse_with_code_search(raw, &config, true).expect("valid fixture");
    let EvaluationCorpus::Tree { root } = data.corpus else {
        panic!("RR_REPLAY requires a materialized local_root");
    };
    let queries: Vec<_> = data
        .examples
        .into_iter()
        .map(|example| example.query)
        .collect();
    assert!(!queries.is_empty(), "empty query bank");
    let terms: HashSet<_> = queries
        .iter()
        .flat_map(|query| {
            query
                .terms()
                .map(|(term, _)| term)
                .chain(query.phrases().iter().flat_map(|phrase| &phrase.terms))
        })
        .map(|term| term.0.as_str())
        .collect();
    let ranker = RankingAlgo::Code;
    let corpus = FileSystemIndexCorpus::new(&root, Some(&root)).with_respect_gitignore(false);
    let build = InvertedIndex::with_terms(&corpus, &config, ranker.index_mode(), Some(&terms));
    assert_eq!(
        build.report.skipped_document_count(),
        0,
        "incomplete corpus"
    );
    let files = build.report.indexed_document_count;
    assert!(files > 0, "empty corpus");
    drop(build.report);
    drop(terms);
    let mut group = c.benchmark_group(format!("replay/{files}"));
    group.sampling_mode(SamplingMode::Flat);
    for (slice, phrases) in [
        ("all", None),
        ("plain", Some(false)),
        ("phrase", Some(true)),
    ] {
        let batch: Vec<_> = queries
            .iter()
            .filter(|q| phrases.is_none_or(|flag| flag != q.phrases().is_empty()))
            .collect();
        if batch.is_empty() {
            continue;
        }
        group.throughput(Throughput::Elements(batch.len() as u64));
        group.bench_function(format!("{slice}/{}", batch.len()), |b| {
            b.iter(|| {
                for query in &batch {
                    black_box(ranker.rank(&build.index, black_box(query), 10));
                }
            });
        });
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(10).warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(3));
    targets = replay
}
criterion_main!(benches);
