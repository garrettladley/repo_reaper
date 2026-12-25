//! Checks that a saved index ranks the same after loading.

use std::fs;

use repo_reaper_index::InvertedIndex;
use repo_reaper_query::AnalyzedQuery;
use repo_reaper_ranking::RankingAlgo;
use repo_reaper_snapshot::{load_snapshot, snapshot_path, write_snapshot};
use repo_reaper_tokenizer::{Config, n_gram_transform};

#[test]
fn snapshot_round_trips_ranked_search_results() {
    let source = tempfile::tempdir().unwrap();
    let index_dir = tempfile::tempdir().unwrap();
    fs::write(source.path().join("a.rs"), "rust rust search").unwrap();
    fs::write(source.path().join("b.rs"), "search").unwrap();
    let config = Config::default();
    let index = InvertedIndex::new(
        source.path(),
        |content| n_gram_transform(content, &config),
        Some(source.path()),
    );
    write_snapshot(&index, index_dir.path(), source.path(), &config).unwrap();
    let json = fs::read_to_string(snapshot_path(index_dir.path())).unwrap();
    assert!(!json.contains('\n'));

    let loaded = load_snapshot(index_dir.path(), source.path(), &config).unwrap();
    let query = AnalyzedQuery::new("rust search", &config);
    let algo = RankingAlgo::BM25(Default::default());

    assert_eq!(
        algo.rank(&loaded, &query, 10),
        algo.rank(&index, &query, 10)
    );
}
