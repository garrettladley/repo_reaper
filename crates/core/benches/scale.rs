//! Benchmarks of indexing, ranking, passages, regex search and the index cache
//! as a generated corpus grows.

#![expect(
    missing_docs,
    reason = "`criterion_group!` expands to an undocumented function"
)]

use std::{env, fs, hint::black_box, path::Path, time::Duration};

use criterion::{Criterion, SamplingMode, Throughput, criterion_group, criterion_main};
use repo_reaper_cache::{Layout, Status, open_frozen, prepare};
use repo_reaper_core::{
    OneIndexed,
    config::Config,
    index::{
        FileSystemIndexCorpus, IndexCorpus, IndexCorpusScan, IndexMode, InvertedIndex,
        StaticQualitySignals,
        inverted_file::{InvertedFileLayout, materialize_compressed_postings},
        skips::SkipTable,
    },
    passages::{DEFAULT_LINES, PassageQuery},
    query::AnalyzedQuery,
    ranking::RankingAlgo,
    regex_search::{RegexSearchEngine, signature_admits},
    tokenizer::{FieldAnalyzer, identifier::lexemes, n_gram_transform},
};
use repo_reaper_workload::{SCALES, SEED, generate, synthetic};
use rust_stemmers::{Algorithm, Stemmer};

/// Isolate analysis and index construction from traversal, opens and
/// scheduling. The default corpus processor feeds owned documents serially.
struct InMemory(IndexCorpusScan);

impl IndexCorpus for InMemory {
    fn scan(&self) -> IndexCorpusScan {
        self.0.clone()
    }
}

fn projection(
    c: &mut Criterion,
    size: &str,
    corpus: &impl IndexCorpus,
    config: &Config,
    issue: &str,
) {
    let mut group = c.benchmark_group(format!("projection/{size}"));
    let cached = InMemory(corpus.scan());
    assert!(cached.0.skipped_documents.is_empty());
    let bytes = cached
        .0
        .documents
        .iter()
        .map(|doc| doc.file_size_bytes)
        .sum();
    group.throughput(Throughput::Bytes(bytes));
    group.sampling_mode(SamplingMode::Flat);
    group.bench_function("full", |b| {
        b.iter(|| InvertedIndex::with_terms(&cached, config, IndexMode::Lexical, None))
    });
    for (kind, text) in [
        ("absent", "qzxnonexistent"),
        ("common", "order status job"),
        ("issue", issue),
    ] {
        let query = AnalyzedQuery::new_code_search(text, config);
        let selected = query.terms().map(|(term, _)| term.0.as_str()).collect();
        group.bench_function(kind, |b| {
            b.iter(|| {
                InvertedIndex::with_terms(
                    &cached,
                    config,
                    IndexMode::Lexical,
                    Some(black_box(&selected)),
                )
            })
        });
    }
    group.finish();
}

fn candidates(c: &mut Criterion, root: &Path, size: &str, index: &InvertedIndex) {
    use rayon::prelude::*;
    use repo_reaper_rg_input::{Scope, read_paths};

    let scope = Scope::new(root).unwrap();
    let mut raw = Vec::new();
    for doc in index.documents() {
        raw.extend_from_slice(root.join(&doc.path).to_str().unwrap().as_bytes());
        raw.push(0);
    }
    let mut group = c.benchmark_group(format!("paths/{size}"));
    group.sampling_mode(SamplingMode::Flat);
    group.throughput(Throughput::Elements(index.num_docs() as u64));
    group.bench_function("resolve", |b| {
        b.iter(|| read_paths(black_box(raw.as_slice()), &scope).unwrap())
    });
    group.bench_function("read", |b| {
        let paths = read_paths(&raw[..], &scope).unwrap();
        assert_eq!(paths.len(), index.num_docs());
        b.iter(|| {
            paths
                .par_iter()
                .map(|p| scope.read(p).unwrap().len())
                .sum::<usize>()
        });
    });
    group.finish();
}

fn snapshots(c: &mut Criterion, root: &Path, size: &str, count: usize, config: &Config) {
    let layout = Layout {
        mode: IndexMode::Lexical,
        respect_gitignore: true,
    };
    let cache = root.with_file_name("snapshot");
    let query = AnalyzedQuery::new_code_search("order status job", config);
    let terms = query.terms().map(|(t, _)| t).collect();
    let mut group = c.benchmark_group(format!("cache/{size}"));
    group.sampling_mode(SamplingMode::Flat);
    group.throughput(Throughput::Elements(count as u64));
    for (label, rebuild, projection) in [
        ("rebuild", true, None),
        ("full", false, None),
        ("projected", false, Some(&terms)),
    ] {
        group.bench_function(label, |b| {
            if !rebuild && !cache.exists() {
                prepare(root, Some(&cache), config, layout, true, None).unwrap();
            }
            let expected = if rebuild {
                Status::Built
            } else {
                Status::Reused
            };
            b.iter(|| {
                let loaded =
                    prepare(root, Some(&cache), config, layout, rebuild, projection).unwrap();
                assert_eq!(loaded.status, expected);
                loaded
            })
        });
    }
    group.bench_function("frozen", |b| {
        if !cache.exists() {
            prepare(root, Some(&cache), config, layout, true, None).unwrap();
        }
        b.iter(|| {
            let loaded = open_frozen(root, &cache, config, layout, Some(&terms)).unwrap();
            assert_eq!(loaded.status, Status::Frozen);
            loaded
        })
    });
    group.finish();
}

fn compressed(c: &mut Criterion, size: &str, index: &InvertedIndex) {
    let mut group = c.benchmark_group(format!("compression/{size}"));
    let rows = index
        .postings_iter()
        .map(|(_, list)| list.len() as u64)
        .sum();
    group.throughput(Throughput::Elements(rows));
    group.bench_function("encode", |b| {
        b.iter(|| materialize_compressed_postings(black_box(index)).unwrap())
    });
    group.bench_function("write", |b| {
        let dir = tempfile::tempdir().unwrap();
        b.iter(|| InvertedFileLayout::write(black_box(index), dir.path()).unwrap())
    });
    let (term, documents) = index
        .postings_iter()
        .max_by_key(|(term, list)| (list.len(), *term))
        .unwrap();
    let list = std::cell::OnceCell::new();
    let load = || {
        list.get_or_init(|| {
            materialize_compressed_postings(index)
                .unwrap()
                .remove(term)
                .unwrap()
        })
    };
    group.throughput(Throughput::Elements(documents.len() as u64));
    group.bench_function("decode", |b| {
        let list = load();
        b.iter(|| black_box(list).decode().unwrap())
    });
    group.bench_function("skips", |b| {
        let list = load();
        b.iter(|| SkipTable::build(black_box(list.bytes()), list.doc_count(), 32).unwrap())
    });
    group.finish();
}

fn source(c: &mut Criterion) {
    let mut group = c.benchmark_group("source");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("input");
    for (name, text) in [
        ("small", "word\n".repeat(320)),
        ("large", "example\n".repeat(1 << 17)),
        ("split", format!("a{}", "🦀".repeat(1 << 18))),
        ("binary", format!("header\0{}", "x".repeat(1 << 20))),
    ] {
        fs::write(&path, text).unwrap();
        let whole = || {
            fs::read_to_string(&path)
                .ok()
                .filter(|s| !s.as_bytes().contains(&0))
        };
        let chunks = || repo_reaper_corpus::read_source(&path).ok();
        assert_eq!(whole(), chunks());
        group.bench_function(format!("{name}/whole"), |b| b.iter(whole));
        group.bench_function(format!("{name}/chunks"), |b| b.iter(chunks));
    }
    group.finish();
}

fn generation(c: &mut Criterion) {
    let seed = env::var("RR_SEED").map_or(SEED, |s| s.parse().expect("RR_SEED must be a u64"));
    let mut group = c.benchmark_group("generation");
    for bytes in [512, 4096, 131072] {
        group.throughput(Throughput::Bytes(bytes as u64));
        group.bench_function(format!("ir/{bytes}"), |b| {
            let mut id = 0;
            b.iter(|| {
                id += 1;
                synthetic::generate(seed, id, bytes)
            });
        });
        group.bench_function(format!("agent/{bytes}"), |b| {
            let mut id = 0;
            b.iter(|| {
                id += 1;
                synthetic::agent_task(seed, id, bytes)
            });
        });
    }
    group.finish();
}

fn scale(c: &mut Criterion) {
    source(c);
    let config = Config {
        n_grams: 1,
        stemmer: Stemmer::create(Algorithm::English),
        stop_words: stop_words::get(stop_words::LANGUAGE::English)
            .iter()
            .map(|s| s.to_string())
            .collect(),
    };
    let mut lexical = c.benchmark_group("tokens");
    for (label, line) in [
        (
            "ascii",
            "pub fn fetchOrder2(customer_id: OrderID) { process_job(customer_id); }\n",
        ),
        (
            "mixed",
            "def выдача_заказов(識別子, Δείγμα, índice, İsim): return 取得_注文(識別子)\n",
        ),
        (
            "prose",
            "when the last worker leaves the queue, cancel the running jobs.\n",
        ),
        (
            "dense",
            "x = (a[i] << 7) | (b[j] >> 1); ++i; j += 2; a[0] &= 0xff;\n",
        ),
    ] {
        let text = line.repeat(256);
        lexical.throughput(Throughput::Bytes(text.len() as u64));
        lexical.bench_function(format!("scan/{label}"), |b| {
            b.iter(|| {
                for word in lexemes(black_box(&text)) {
                    black_box(word);
                }
            });
        });
        lexical.bench_function(label, |b| {
            b.iter(|| {
                let mut words = 0;
                FieldAnalyzer::Code.for_each_token(black_box(&text), &config, |token| {
                    black_box(token);
                    words += 1;
                });
                black_box(words)
            })
        });
    }
    lexical.finish();
    let mut hints = c.benchmark_group("hints");
    for (label, text) in [
        (
            "declarations",
            "pub fn fetchOrder2(customer_id: OrderID) { process_job(customer_id); }\n".repeat(512),
        ),
        (
            "mixed",
            "  def 取得_注文(識別子):\n    return fetch(識別子, \"注文\")  # 顧客\n".repeat(512),
        ),
        (
            "dense",
            "x='a';y=\"t\";/* b */v=`界`; // note\n".repeat(1024),
        ),
        (
            "single-line",
            "field + (customer_id * item_count);".repeat(8192),
        ),
    ] {
        hints.throughput(Throughput::Bytes(text.len() as u64));
        hints.bench_function(label, |b| {
            b.iter(|| repo_reaper_code_intelligence::Hints::scan(black_box(&text)))
        });
    }
    hints.finish();
    let mut filters = c.benchmark_group("regex-filter");
    for (label, text) in [
        (
            "source",
            "let value = process_records(Some(request_id));\n".repeat(4096),
        ),
        ("repetitive", "a".repeat(256 * 1024)),
        (
            "multibyte",
            "def 価格(品番, Δείγμα): return 価格表[品番]\n".repeat(2048),
        ),
    ] {
        filters.throughput(Throughput::Bytes(text.len() as u64));
        filters.bench_function(label, |b| {
            b.iter(|| signature_admits(black_box("update_record"), black_box(&text)))
        });
    }
    filters.finish();
    let selected = env::var("RR_SCALE").unwrap_or_else(|_| "micro,small".into());
    let seed = env::var("RR_SEED").map_or(SEED, |s| s.parse().expect("RR_SEED must be a u64"));
    for size in selected.split(',') {
        let (_, docs) = SCALES
            .iter()
            .find(|(name, _)| size == *name)
            .expect("unknown RR_SCALE");
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("tree");
        let fixture = generate(&root, *docs, seed).unwrap();
        let mut build = c.benchmark_group(format!("build/{size}"));
        build.sampling_mode(SamplingMode::Flat);
        build.throughput(Throughput::Bytes(fixture.bytes));
        build.bench_function("unfielded", |b| {
            b.iter(|| {
                InvertedIndex::new(
                    &root,
                    |s| n_gram_transform(black_box(s), &config),
                    Some(&root),
                )
            })
        });
        build.bench_function("fielded", |b| {
            b.iter(|| InvertedIndex::new_fielded(&root, black_box(&config), Some(&root)))
        });
        let selected = ["order", "status", "job"].into_iter().collect();
        let corpus = FileSystemIndexCorpus::new(&root, Some(&root));
        for (label, mode, terms) in [
            ("ranked", IndexMode::Ranked, None),
            ("projected", IndexMode::Ranked, Some(&selected)),
            ("lexical", IndexMode::Lexical, None),
            ("lexical_projected", IndexMode::Lexical, Some(&selected)),
        ] {
            build.bench_function(label, |b| {
                b.iter(|| InvertedIndex::with_terms(&corpus, black_box(&config), mode, terms))
            });
        }
        build.finish();
        snapshots(c, &root, size, *docs, &config);

        let index = InvertedIndex::new_fielded(&root, &config, Some(&root));
        assert_eq!(index.num_docs(), *docs);
        candidates(c, &root, size, &index);
        compressed(c, size, &index);
        let mut rank = c.benchmark_group(format!("rank/{size}"));
        let rare = fixture.examples[0]["query"].as_str().unwrap();
        let path = fixture.examples[1]["query"].as_str().unwrap();
        let trace = format!("status failed for job\n{path}:23");
        let paths = format!("{trace}\nwrapper.diff:42 and server.cfg:55");
        for (kind, text) in [
            ("identifier", rare),
            ("path", path),
            ("trace", trace.as_str()),
            ("trace-many", paths.as_str()),
            ("common", "order status job"),
            ("phrase", "\"status 42\""),
            ("phrase-missing", "\"status zqxnohit\""),
            ("phrase-common", "\"for job\""),
            ("absent", "qzxnonexistent"),
        ] {
            let query = AnalyzedQuery::new_code_search(text, &config);
            for algo in ["bm25-proximity", "bm25f", "code"] {
                let ranker = algo.parse::<RankingAlgo>().unwrap();
                rank.bench_function(format!("{algo}/{kind}"), |b| {
                    b.iter(|| ranker.rank(black_box(&index), black_box(&query), 10))
                });
            }
        }
        // A ubiquitous term with many tied scores exercises path
        // tie-breakers for small and large output budgets.
        let tied = AnalyzedQuery::new_code_search("status", &config);
        for k in [1, 10, 32, 64, 128] {
            rank.bench_function(format!("code/tied-{k}"), |b| {
                b.iter(|| RankingAlgo::Code.rank(black_box(&index), black_box(&tied), k))
            });
        }
        rank.finish();

        // Include analysis on every request. The rank-only benchmarks above
        // deliberately reuse their parsed queries.
        let issue = format!(
            "Order status update fails during job processing\n\
             Calling `{rare}` leaves the customer status unchanged.\n{}",
            (0..16)
                .map(|i| format!("worker_{i}: retry job for order_{i} returned a stale status\n"))
                .collect::<String>()
        );
        projection(c, size, &corpus, &config, &issue);
        let mut request = c.benchmark_group(format!("request/{size}"));
        let nearby = format!("{rare} status");
        for (kind, text) in [
            ("identifier", rare),
            ("issue", issue.as_str()),
            ("cooccurrence", nearby.as_str()),
        ] {
            request.bench_function(kind, |b| {
                b.iter(|| {
                    let query = AnalyzedQuery::new_code_search(black_box(text), &config);
                    black_box(RankingAlgo::Code.rank(&index, &query, 10));
                    black_box(PassageQuery::new(&index, &query, &config));
                })
            });
            request.bench_function(format!("explain-{kind}"), |b| {
                b.iter(|| {
                    let query = AnalyzedQuery::new_code_search(black_box(text), &config);
                    black_box(RankingAlgo::Code.rank_with_explanations(&index, &query, 10));
                    black_box(PassageQuery::new(&index, &query, &config));
                })
            });
        }
        request.finish();

        let source_path = fixture.examples[0]["results"][0]["path"].as_str().unwrap();
        let source = fs::read_to_string(root.join(source_path)).unwrap();
        let query = AnalyzedQuery::new_code_search(rare, &config);
        let plan = PassageQuery::new(&index, &query, &config);
        let mut passages = c.benchmark_group(format!("passage/{size}"));
        for copies in [1, 128] {
            let text = source.repeat(copies);
            let location = text.lines().count().div_ceil(2);
            let hint = format!("{rare} {source_path}:{location}");
            let hinted = AnalyzedQuery::new_code_search(&hint, &config);
            let located = PassageQuery::new(&index, &hinted, &config);
            passages.throughput(Throughput::Bytes(text.len() as u64));
            passages.bench_function(format!("{copies}x"), |b| {
                b.iter(|| plan.select(black_box(&text), FieldAnalyzer::Code, DEFAULT_LINES))
            });
            passages.bench_function(format!("location-{copies}x"), |b| {
                let path = std::path::Path::new(source_path);
                b.iter(|| {
                    located.select_in(
                        path,
                        OneIndexed::MIN,
                        black_box(&text),
                        FieldAnalyzer::Code,
                        DEFAULT_LINES,
                    )
                })
            });
        }
        for (name, text) in [
            ("sparse", format!("{}{rare}\n", "\n".repeat(1 << 18))),
            ("dense", format!("{rare}\r\n").repeat(4096)),
            ("empty-rows", "\n".repeat(1 << 18)),
        ] {
            passages.throughput(Throughput::Bytes(text.len() as u64));
            passages.bench_function(name, |b| {
                b.iter(|| plan.select(black_box(&text), FieldAnalyzer::Code, DEFAULT_LINES))
            });
            if name == "dense" {
                let query = AnalyzedQuery::new_code_search(&format!("{rare} status"), &config);
                let partial = PassageQuery::new(&index, &query, &config);
                assert!(index.doc_freq(&repo_reaper_types::Term("status".into())) > 0);
                assert!(!text.contains("status"));
                passages.bench_function("partial", |b| {
                    b.iter(|| partial.select(black_box(&text), FieldAnalyzer::Code, DEFAULT_LINES))
                });
            }
        }
        passages.finish();

        let engine = RegexSearchEngine::new(&root);
        let mut regex = c.benchmark_group(format!("regex/{size}"));
        regex.throughput(Throughput::Bytes(fixture.bytes));
        regex.bench_function("scan", |b| {
            b.iter(|| engine.search(black_box(r"status 42\b")).unwrap())
        });
        regex.bench_function("first", |b| {
            b.iter(|| {
                engine
                    .clone()
                    .into_batch()
                    .visit_borrowed(black_box(r"status 42\b"), |_| Ok(()))
                    .unwrap()
            })
        });
        regex.finish();
        let literal = rare.split_whitespace().nth(2).unwrap();
        let mut repeated = c.benchmark_group(format!("regex-warm/{size}"));
        let mut batch = engine.into_batch();
        let mut built = false;
        for (name, pattern) in [
            ("literal", literal),
            ("variable", "serialize_[a-z]+_report_12"),
            ("missing", "absent_search_135790"),
            ("short", r"\b42\b"),
        ] {
            repeated.bench_function(name, |b| {
                if !built {
                    batch.visit_borrowed("warmup", |_| Ok(())).unwrap();
                    built = true;
                }
                b.iter(|| {
                    batch
                        .visit_borrowed(black_box(pattern), |_| Ok(()))
                        .unwrap()
                })
            });
        }
        repeated.finish();
    }
}

#[cfg(feature = "tree-sitter")]
fn syntax(c: &mut Criterion) {
    use repo_reaper_core::{code_intelligence::extract, tokenizer::FileType};

    let inputs = [
        (
            "a.rs",
            "// first\npub fn submit_job() -> String { String::new() }",
        ),
        ("b.go", "package work\nfunc RunTask() {}"),
        (
            "c.py",
            "from jobs import api\ndef queue_job():\n    return api()",
        ),
        (
            "d.tsx",
            "export function View() { return <main>Done</main> }",
        ),
        ("e.md", "# System\n\nCache syntax captures.\n"),
    ];
    let mut group = c.benchmark_group("syntax");
    group.throughput(Throughput::Elements(inputs.len() as u64));
    for (label, same) in [("mixed", false), ("single", true)] {
        group.bench_function(label, |b| {
            b.iter(|| {
                for &input in &inputs {
                    let (name, content) = if same { inputs[0] } else { input };
                    let path = Path::new(name);
                    black_box(
                        extract(FileType::detect(path), path, black_box(content))
                            .unwrap()
                            .unwrap(),
                    );
                }
            })
        });
    }
    group.finish();
}

#[cfg(not(feature = "tree-sitter"))]
fn syntax(_: &mut Criterion) {}

fn quality(c: &mut Criterion) {
    let path = Path::new("src/package/worker.ext");
    let mut group = c.benchmark_group("quality");
    for (label, text) in [
        (
            "tiny",
            "import work\nexport function run() { work() }\n".to_owned(),
        ),
        (
            "source",
            "    values[index] = process_item(value)\n".repeat(1024),
        ),
        (
            "long_line",
            format!("import api\n{}\n", "v".repeat(128 * 1024)),
        ),
    ] {
        group.throughput(Throughput::Bytes(text.len() as u64));
        group.bench_function(label, |b| {
            b.iter(|| {
                StaticQualitySignals::analyze(black_box(path), black_box(&text), text.len() as u64)
            })
        });
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(15).warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(3));
    targets = scale, syntax, quality, generation
}
criterion_main!(benches);
