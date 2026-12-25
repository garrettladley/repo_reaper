//! Checks that cached indexes match a fresh build after edits and corruption.

use std::{collections::HashSet, fs, path::Path};

use repo_reaper_cache::{CacheError, Layout, Status, open_frozen, prepare};
use repo_reaper_corpus::FileSystemIndexCorpus;
use repo_reaper_index::InvertedIndex;
use repo_reaper_query::AnalyzedQuery;
use repo_reaper_ranking::RankingAlgo;
use repo_reaper_reader::IndexMode;
use repo_reaper_tokenizer::Config;
use repo_reaper_types::Term;
use rust_stemmers::{Algorithm, Stemmer};

const LAYOUT: Layout = Layout {
    mode: IndexMode::Ranked,
    respect_gitignore: true,
};

fn config() -> Config {
    Config {
        n_grams: 1,
        stemmer: Stemmer::create(Algorithm::English),
        stop_words: HashSet::new(),
    }
}

fn fresh(root: &Path, cache: &Path, config: &Config) -> InvertedIndex {
    let root = fs::canonicalize(root).unwrap();
    let corpus =
        FileSystemIndexCorpus::new(&root, Some(&root)).excluding(fs::canonicalize(cache).unwrap());
    InvertedIndex::from_corpus_fielded(&corpus, config).index
}

fn same_results(a: &InvertedIndex, b: &InvertedIndex, config: &Config) {
    assert_eq!(a.num_docs(), b.num_docs());
    assert_eq!(a.corpus_stats(10), b.corpus_stats(10));
    for text in [
        "oldTag",
        "newTag",
        "fn core",
        "key",
        "missing",
        "hello world",
        "alpha beta",
        "test",
    ] {
        let q = AnalyzedQuery::new_code_search(text, config);
        for algorithm in ["code", "bm25-proximity", "bm25f", "tfidf", "ql"] {
            let ranker = algorithm.parse::<RankingAlgo>().unwrap();
            assert_eq!(
                ranker.rank(a, &q, 10),
                ranker.rank(b, &q, 10),
                "{text} / {algorithm}"
            );
        }
    }
}

#[test]
fn frozen_reads_keep_one_version_even_after_a_new_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let cache = root.join(".rr");
    let config = config();
    let path = Path::new("one");
    fs::write(root.join(path), "alpha beta").unwrap();
    let build = || prepare(root, Some(&cache), &config, LAYOUT, true, None).unwrap();
    let first = build();
    let full = open_frozen(root, &cache, &config, LAYOUT, None).unwrap();
    assert_eq!(full.status, Status::Frozen);
    assert!(full.tracker.is_none());
    same_results(&first.index, &full.index, &config);
    let query = AnalyzedQuery::new_code_search("alpha beta", &config);
    let mut frozen = open_frozen(root, &cache, &config, LAYOUT, Some(&HashSet::new())).unwrap();
    fs::write(root.join(path), "delta beta").unwrap();
    let second = build();
    frozen.include(query.terms().map(|(t, _)| t)).unwrap();
    let rank =
        |loaded: &repo_reaper_cache::Loaded| RankingAlgo::Code.rank(&loaded.index, &query, 10);
    assert_eq!(rank(&first), rank(&frozen));
    assert_ne!(rank(&first), rank(&second));
    frozen.verify_source(path, "alpha beta").unwrap();
    assert!(frozen.verify_source(path, "delta beta").is_err());
    assert!(
        frozen
            .verify_source(Path::new("new"), "alpha beta")
            .is_err()
    );
}

#[test]
fn invalidate_same_length_edits_even_with_restored_mtime_and_reconcile_gaps() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let cache = root.join(".rr");
    let config = config();
    let load = || prepare(root, Some(&cache), &config, LAYOUT, false, None).unwrap();
    for (name, text) in [
        ("a.rs", "fn oldTag() {}"),
        ("b.cf", "alpha beta"),
        ("c.go", "key"),
        ("d.py", "hello world"),
    ] {
        fs::write(root.join(name), text).unwrap();
    }
    assert_eq!(load().status, Status::Built);
    let first = load();
    assert_eq!(first.status, Status::Reused);
    assert_eq!(first.index.num_docs(), 4);
    let stable_id = first.index.doc_id(Path::new("d.py"));
    let original = root.join("a.rs");
    let time = fs::metadata(&original).unwrap().modified().unwrap();
    fs::write(&original, "fn newTag() {}").unwrap();
    fs::File::options()
        .write(true)
        .open(&original)
        .unwrap()
        .set_modified(time)
        .unwrap();
    fs::remove_file(root.join("b.cf")).unwrap();
    fs::rename(root.join("c.go"), root.join("new.go")).unwrap();
    fs::write(root.join("e.rb"), "fn core()").unwrap();
    let updated = load();
    assert_eq!(
        updated.status,
        Status::Updated {
            changed: 3,
            removed: 2
        }
    );
    let full = fresh(root, &cache, &config);
    same_results(&updated.index, &full, &config);
    let warm = load();
    assert_eq!(warm.status, Status::Reused);
    assert_eq!(warm.index.doc_id(Path::new("d.py")), stable_id);
    same_results(&warm.index, &full, &config);
    let frozen = open_frozen(root, &cache, &config, LAYOUT, Some(&HashSet::new())).unwrap();
    for (path, text) in [
        ("a.rs", "fn newTag() {}"),
        ("d.py", "hello world"),
        ("new.go", "key"),
        ("e.rb", "fn core()"),
    ] {
        frozen.verify_source(Path::new(path), text).unwrap();
        assert!(frozen.verify_source(Path::new(path), "alpha beta").is_err());
    }
    assert!(
        frozen
            .verify_source(Path::new("b.cf"), "alpha beta")
            .is_err()
    );
}

#[test]
fn warm_projection_only_decodes_requested_terms_with_global_document_statistics() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let cache = root.join("cache");
    let config = config();
    for i in 0..90 {
        fs::write(
            root.join(format!("unit{i}.rs")),
            format!("fn parseRequest() {{ let long_name_{i} = {i}; }}"),
        )
        .unwrap();
    }
    let full = prepare(root, Some(&cache), &config, LAYOUT, true, None).unwrap();
    let query = AnalyzedQuery::new_code_search("parseRequest", &config);
    let terms = query.terms().map(|(term, _)| term).collect();
    let projected = prepare(root, Some(&cache), &config, LAYOUT, false, Some(&terms)).unwrap();
    assert_eq!(projected.status, Status::Reused);
    assert!(projected.tracker.is_none());
    assert_eq!(projected.index.num_docs(), 90);
    assert!(projected.index.vocabulary_size() <= terms.len());
    assert!(full.index.get_postings(&Term("let".into())).is_some());
    assert!(projected.index.get_postings(&Term("let".into())).is_none());
    for name in ["code", "bm25f", "bm25", "bm25-proximity", "tfidf"] {
        let algo = name.parse::<RankingAlgo>().unwrap();
        assert_eq!(
            algo.rank(&projected.index, &query, 10),
            algo.rank(&full.index, &query, 10)
        );
    }
}

#[test]
fn projection_reuses_its_original_snapshot_and_only_resolves_new_terms() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let cache = root.join("cache");
    let config = config();
    let src = root.join("z.unknown");
    fs::write(&src, "alpha beta gamma").unwrap();
    let full = prepare(root, Some(&cache), &config, LAYOUT, true, None).unwrap();
    let mut reader = prepare(
        root,
        Some(&cache),
        &config,
        LAYOUT,
        false,
        Some(&HashSet::new()),
    )
    .unwrap();
    assert_eq!(reader.index.vocabulary_size(), 0);
    assert!(reader.tracker.is_none());
    fs::write(&src, "delta alpha").unwrap();
    let fresh = prepare(root, Some(&cache), &config, LAYOUT, true, None).unwrap();
    let beta = Term("beta".into());
    assert!(fresh.index.get_postings(&beta).is_none());
    reader
        .include([&beta, &beta, &Term("delta".into())].into_iter())
        .unwrap();
    assert_eq!(reader.index.vocabulary_size(), 1);
    assert_eq!(
        reader.index.get_postings(&beta),
        full.index.get_postings(&beta)
    );
    for (term, list) in full.index.postings_iter() {
        reader.include(std::iter::once(term)).unwrap();
        assert_eq!(reader.index.get_postings(term), Some(list));
    }
    assert_eq!(reader.index.vocabulary_size(), full.index.vocabulary_size());
    same_results(&reader.index, &full.index, &config);
}

#[test]
fn changing_the_stemmer_rebuilds_the_index() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let cache = root.join("cache");
    fs::write(root.join("guide.md"), "running").unwrap();
    let english = config();
    let french = Config {
        stemmer: Stemmer::create(Algorithm::French),
        ..config()
    };
    // The other modes keep exact tokens.
    let layout = Layout {
        mode: IndexMode::Plain,
        ..LAYOUT
    };
    let load = |config| prepare(root, Some(&cache), config, layout, false, None).unwrap();
    let freq = |index: &InvertedIndex, term: &str| index.doc_freq(&Term(term.into()));

    let mut first = load(&english);
    assert_eq!(first.status, Status::Built);
    assert_eq!(freq(&first.index, "run"), 1);
    assert_eq!(load(&english).status, Status::Reused);
    let mut tracker = first.tracker.take().unwrap();
    assert!(matches!(
        tracker.refresh(&mut first.index, &french),
        Err(CacheError::Incompatible)
    ));
    assert!(matches!(
        open_frozen(root, &cache, &french, layout, None),
        Err(CacheError::Incompatible)
    ));

    let rebuilt = load(&french);
    assert_eq!(rebuilt.status, Status::Built);
    assert_eq!(freq(&rebuilt.index, "run"), 0);
    assert_eq!(freq(&rebuilt.index, "running"), 1);
    assert_eq!(load(&french).status, Status::Reused);
}

#[test]
fn corruption_layout_and_root_mismatch_rebuild_without_using_foreign_rows() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let cache = root.join("cache");
    let config = config();
    fs::write(root.join("one.rs"), "fn first() {}").unwrap();
    let load = |layout| prepare(root, Some(&cache), &config, layout, false, None).unwrap();
    let expected = load(LAYOUT);
    let file = cache.join("ranked.rr");
    for pos in [0, 8, 15, fs::metadata(&file).unwrap().len() as usize - 1] {
        let mut bytes = fs::read(&file).unwrap();
        bytes[pos] ^= 0x80;
        fs::write(&file, bytes).unwrap();
        let after = load(LAYOUT);
        assert_eq!(after.status, Status::Built);
        same_results(&after.index, &expected.index, &config);
    }
    fs::write(&file, b"partial").unwrap();
    assert_eq!(load(LAYOUT).status, Status::Built);
    let lexical = Layout {
        mode: IndexMode::Lexical,
        ..LAYOUT
    };
    assert_eq!(load(lexical).status, Status::Built);
    assert_eq!(load(lexical).status, Status::Reused);
    assert_eq!(load(LAYOUT).status, Status::Built);
    assert_eq!(
        load(Layout {
            mode: IndexMode::Plain,
            ..LAYOUT
        })
        .status,
        Status::Built
    );
    assert_eq!(load(LAYOUT).status, Status::Built);
    let other = tempfile::tempdir().unwrap();
    let empty = prepare(other.path(), Some(&cache), &config, LAYOUT, false, None).unwrap();
    assert_eq!(empty.status, Status::Built);
    assert_eq!(empty.index.num_docs(), 0);
    assert!(prepare(root, Some(root), &config, LAYOUT, false, None).is_err());
}

#[test]
fn refresh_handles_ignore_rules_nested_cache_and_large_changes() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir(root.join(".git")).unwrap();
    let cache = root.join("cache");
    let config = config();
    fs::write(root.join("file.txt"), "key").unwrap();
    let mut live = prepare(root, Some(&cache), &config, LAYOUT, false, None).unwrap();
    let mut tracker = live.tracker.take().unwrap();
    fs::write(root.join(".gitignore"), "file.txt\n").unwrap();
    assert!(matches!(
        tracker.refresh(&mut live.index, &config).unwrap(),
        Status::Updated { .. }
    ));
    assert!(live.index.doc_id(Path::new("file.txt")).is_none());
    same_results(&live.index, &fresh(root, &cache, &config), &config);
    fs::write(root.join(".gitignore"), "").unwrap();
    for i in 0..12 {
        fs::write(root.join(format!("x{i}.rb")), "hello world").unwrap();
    }
    assert_eq!(
        tracker.refresh(&mut live.index, &config).unwrap(),
        Status::Built
    );
    assert_eq!(
        tracker.refresh(&mut live.index, &config).unwrap(),
        Status::Reused
    );
    same_results(&live.index, &fresh(root, &cache, &config), &config);
    fs::write(root.join("file.txt"), [0xff]).unwrap();
    tracker.refresh(&mut live.index, &config).unwrap();
    assert!(live.index.doc_id(Path::new("file.txt")).is_none());
}

#[test]
fn cache_retains_ranking_inputs_without_copies_of_source_captures() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let cache = root.join("cache");
    let config = config();
    let load = || prepare(root, Some(&cache), &config, LAYOUT, false, None).unwrap();
    let source = root.join("module.rs");
    for name in ["oldTag", "newTag"] {
        fs::write(
            &source,
            format!("// alpha beta\nfn {name}() {{ let key = \"hello world\"; }}\n"),
        )
        .unwrap();
        for _ in 0..2 {
            let compact = load().index;
            let rich = fresh(root, &cache, &config);
            same_results(&compact, &rich, &config);
            let mut expected = rich.documents().next().unwrap().clone();
            assert!(!expected.features.is_empty());
            expected.features.clear();
            expected.field_spans.clear();
            assert_eq!(compact.documents().next().unwrap(), &expected);
            for (term, list) in rich.postings_iter() {
                let actual = compact.get_postings(term).unwrap();
                assert_eq!(actual.len(), list.len());
                for (id, row) in list {
                    assert_eq!(actual.get(&id), Some(row));
                }
            }
        }
    }
}

#[test]
fn same_file_count_can_still_hide_removals_and_new_files() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let cache = root.join("cache");
    let config = config();
    let load = || prepare(root, Some(&cache), &config, LAYOUT, false, None).unwrap();
    for name in ["one.rb", "two.rb", "keep.rb", "update.rb"] {
        fs::write(root.join(name), "oldTag").unwrap();
    }
    let mut live = load();
    let kept = live.index.doc_id(Path::new("keep.rb")).unwrap();
    let update = live.index.doc_id(Path::new("update.rb")).unwrap();
    let mut tracker = live.tracker.take().unwrap();
    for _ in 0..2 {
        assert_eq!(
            tracker.refresh(&mut live.index, &config).unwrap(),
            Status::Reused
        );
    }
    fs::remove_file(root.join("one.rb")).unwrap();
    fs::write(root.join("two.rb"), b"binary\0content").unwrap();
    for name in ["z.rb", "a.rb", "update.rb"] {
        fs::write(root.join(name), "newTag").unwrap();
    }
    assert_eq!(
        tracker.refresh(&mut live.index, &config).unwrap(),
        Status::Updated {
            changed: 3,
            removed: 2
        }
    );
    assert_eq!(live.index.num_docs(), 4);
    assert_eq!(live.index.doc_id(Path::new("keep.rb")), Some(kept));
    assert_eq!(live.index.doc_id(Path::new("update.rb")), Some(update));
    assert!(live.index.doc_id(Path::new("one.rb")).is_none());
    assert!(live.index.doc_id(Path::new("two.rb")).is_none());
    assert!(
        live.index.doc_id(Path::new("a.rb")).unwrap()
            < live.index.doc_id(Path::new("z.rb")).unwrap()
    );
    let reopened = load();
    assert_eq!(reopened.status, Status::Reused);
    same_results(&reopened.index, &fresh(root, &cache, &config), &config);
}

#[test]
fn edited_projection_merges_lazy_lists_once_and_keeps_the_same_base() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let cache = root.join("cache");
    let config = config();
    for (path, content) in [
        ("update.z", "shared oldTag"),
        ("stable.z", "shared hello world"),
        ("removed.z", "key"),
        ("move.z", "left"),
    ] {
        fs::write(root.join(path), content).unwrap();
    }
    let full = || prepare(root, Some(&cache), &config, LAYOUT, false, None).unwrap();
    let base = full();
    let bytes = fs::read(cache.join("ranked.rr")).unwrap();
    fs::write(root.join("update.z"), "shared shared newTag").unwrap();
    fs::remove_file(root.join("removed.z")).unwrap();
    fs::rename(root.join("move.z"), root.join("moved.z")).unwrap();
    fs::write(root.join("new.z"), "hello shared").unwrap();

    let expect = fresh(root, &cache, &config);
    let shared = Term("shared".into());
    let selected = HashSet::from([&shared]);
    let projected =
        || prepare(root, Some(&cache), &config, LAYOUT, false, Some(&selected)).unwrap();
    let mut view = projected();
    assert_eq!(
        view.status,
        Status::Overlay {
            changed: 3,
            removed: 2
        }
    );
    assert_eq!(fs::read(cache.join("ranked.rr")).unwrap(), bytes);
    assert_eq!(view.index.vocabulary_size(), 1);
    assert_eq!(view.index.get_postings(&shared).unwrap().len(), 3);
    assert_eq!(
        view.index.doc_id(Path::new("update.z")),
        base.index.doc_id(Path::new("update.z"))
    );
    assert!(view.index.doc_id(Path::new("move.z")).is_none());
    assert_eq!(view.index.avg_doc_length(), expect.avg_doc_length());
    assert_eq!(projected().status, view.status);

    // A concurrent writer replaces the file. Resolve another query against
    // the original file descriptor and the original in-memory replacements.
    fs::write(root.join("stable.z"), "unrelated").unwrap();
    assert!(matches!(full().status, Status::Updated { .. }));
    assert_eq!(full().status, Status::Reused);
    for _ in 0..2 {
        view.include(
            base.index
                .postings_iter()
                .chain(expect.postings_iter())
                .map(|(term, _)| term),
        )
        .unwrap();
        same_results(&view.index, &expect, &config);
        assert!(view.index.get_postings(&Term("oldtag".into())).is_none());
        assert!(view.index.get_postings(&Term("key".into())).is_none());
        assert_eq!(
            view.index
                .get_postings(&Term("newtag".into()))
                .unwrap()
                .len(),
            1
        );
    }
}

#[test]
fn larger_projections_persist_compacted_snapshots() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let cache = root.join("cache");
    let config = config();
    let select = HashSet::new();
    let read = || {
        prepare(root, Some(&cache), &config, LAYOUT, false, Some(&select))
            .unwrap()
            .status
    };
    for i in 0..258 {
        fs::write(root.join(format!("d{i}.z")), "hello").unwrap();
    }
    assert_eq!(read(), Status::Built);
    for i in 0..256 {
        fs::remove_file(root.join(format!("d{i}.z"))).unwrap();
    }
    assert_eq!(
        read(),
        Status::Overlay {
            changed: 0,
            removed: 256
        }
    );
    fs::remove_file(root.join("d256.z")).unwrap();
    assert_eq!(
        read(),
        Status::Updated {
            changed: 0,
            removed: 257
        }
    );
    assert_eq!(read(), Status::Reused);
    for extra in 0..2 {
        fs::write(root.join("d257.z"), vec![b' '; 512 * 1024 + extra]).unwrap();
        if extra == 0 {
            assert_eq!(
                read(),
                Status::Overlay {
                    changed: 1,
                    removed: 0
                }
            );
        } else {
            assert_eq!(
                read(),
                Status::Updated {
                    changed: 1,
                    removed: 0
                }
            );
        }
    }
    assert_eq!(read(), Status::Reused);
}
