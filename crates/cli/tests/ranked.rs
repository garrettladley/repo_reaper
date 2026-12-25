//! Checks ranked JSON output, excerpts and frozen indexes on the command line.

use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

use serde_json::Value;

fn search(cwd: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rr"))
        .current_dir(cwd)
        .args(args)
        .env("RAYON_NUM_THREADS", "2")
        .env_remove("RR_TRACE")
        .output()
        .unwrap()
}

fn hits(output: Output) -> Vec<Value> {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stderr.is_empty());
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn short_first_excerpt_releases_lines_to_the_next() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join("contextMarker.rs"),
        "fn contextMarker() {}\n",
    )
    .unwrap();
    fs::write(dir.path().join("other.rs"), "contextMarker\n".repeat(100)).unwrap();
    for flags in [&["--json"][..], &["--json", "--explain"]] {
        let mut args = vec!["contextMarker", "--context-lines", "34"];
        args.extend_from_slice(flags);
        let found = hits(search(dir.path(), &args));
        assert_eq!(found.len(), 2);
        assert_eq!(found[0]["path"], "contextMarker.rs");
        assert_eq!(found[1]["content"], "contextMarker\n".repeat(33));
    }
}

#[test]
fn share_context_across_actual_hits_and_keep_paths_after_exhaustion() {
    let dir = tempfile::tempdir().unwrap();
    for name in ["one", "two", "three"] {
        fs::write(dir.path().join(name), "contextMarker\r\n".repeat(100)).unwrap();
    }
    let search_hits = |budget, explain| {
        let mut args = vec!["contextMarker", "--json", "--context-lines", budget];
        if explain {
            args.push("--explain");
        }
        hits(search(dir.path(), &args))
    };
    let full = search_hits("34", false);
    assert_eq!(full.len(), 3);
    for (hit, lines) in full.iter().zip([24, 8, 2]) {
        assert_eq!(hit["content"], "contextMarker\r\n".repeat(lines));
        assert_eq!(hit["start"], 1);
        assert_eq!(hit["end"], lines);
    }
    let short = search_hits("2", true);
    assert_eq!(short.len(), full.len());
    for (rank, (a, b)) in full.iter().zip(short).enumerate() {
        assert_eq!(a["path"], b["path"]);
        assert_eq!(a["score"], b["score"]);
        assert!(b.get("scores").is_some());
        if rank < 2 {
            assert_eq!(b["content"], "contextMarker\r\n");
        } else {
            for key in ["content", "start", "end", "start_byte", "end_byte"] {
                assert!(b.get(key).is_none());
            }
        }
    }
    for extra in [&["--files"][..], &["--lines", "21"], &["--suggest"]] {
        let mut args = vec!["contextMarker", "--context-lines", "21"];
        args.extend_from_slice(extra);
        assert_eq!(search(dir.path(), &args).status.code(), Some(2));
    }
    for args in [
        &["contextMarker", "--context-lines", "0"][..],
        &["--context-lines", "3"],
    ] {
        assert_eq!(search(dir.path(), args).status.code(), Some(2));
    }
}

#[test]
fn frozen_use_requires_an_existing_compatible_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir(root.join("src")).unwrap();
    fs::write(root.join("src/fragment"), "alpha beta").unwrap();
    let args = ["--index-dir", "idx", "--json", "alpha", "src"];
    let mut frozen = args.to_vec();
    frozen.push("--frozen-index");
    let index = root.join("idx/ranked.rr");
    assert_eq!(search(root, &frozen).status.code(), Some(2));
    assert!(!root.join("idx").exists());
    let expected = hits(search(root, &args));
    assert_eq!(hits(search(root, &frozen)), expected);
    let before = fs::read(&index).unwrap();
    for flags in [
        &["--reindex"][..],
        &["--rg-json", "unrelated"],
        &["--respect-gitignore", "false"],
        &["-r", "bm25"],
    ] {
        let mut invalid = frozen.clone();
        invalid.extend_from_slice(flags);
        assert_eq!(search(root, &invalid).status.code(), Some(2), "{flags:?}");
    }
    assert_eq!(
        search(root, &["alpha", "--frozen-index"]).status.code(),
        Some(2)
    );
    assert_eq!(
        search(root, &["--index-dir", "idx", "--frozen-index"])
            .status
            .code(),
        Some(2)
    );
    assert_eq!(fs::read(&index).unwrap(), before);
}

#[test]
fn frozen_paths_stay_fixed_and_stale_excerpts_cannot_mix_with_scores() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir(root.join("src")).unwrap();
    for path in ["a", "b"] {
        fs::write(root.join("src").join(path), "alpha").unwrap();
    }
    let normal = ["--index-dir", "idx", "--json", "alpha", "src"];
    let expected = hits(search(root, &normal));
    assert_eq!(expected.len(), 2);
    let mut frozen = normal.to_vec();
    frozen.push("--frozen-index");
    let index = root.join("idx/ranked.rr");
    let before = fs::read(&index).unwrap();
    fs::write(root.join("src/c"), "alpha").unwrap();
    assert_eq!(hits(search(root, &frozen)), expected);
    let changed = expected[1]["path"].as_str().unwrap();
    fs::write(root.join("src").join(changed), "delta").unwrap();
    let stale = search(root, &frozen);
    assert_eq!(stale.status.code(), Some(2));
    assert!(stale.stdout.is_empty());
    assert!(String::from_utf8_lossy(&stale.stderr).contains("frozen index"));
    frozen.push("--files");
    let files = hits(search(root, &frozen));
    assert_eq!(files.len(), expected.len());
    for (file, original) in files.iter().zip(&expected) {
        assert_eq!(file["path"], original["path"]);
        assert_eq!(file["score"], original["score"]);
    }
    assert_eq!(fs::read(&index).unwrap(), before);
    let fresh = hits(search(root, &normal));
    assert_eq!(fresh.len(), 2);
    assert!(fresh.iter().any(|hit| hit["path"] == "c"));
    assert!(fresh.iter().all(|hit| hit["path"] != changed));
}

#[test]
fn suggests_literal_arguments_without_opening_the_checkout() {
    let tmp = tempfile::tempdir().unwrap();
    let query = "readPacket alpha_beta\nfooter";
    let result = search(
        tmp.path(),
        &["--suggest", "--json", "-n2", "-d", "absent", query],
    );
    assert_eq!(hits(result), ["readPacket", "alpha_beta"]);
    let plain = search(tmp.path(), &["--suggest", "-n1", query]);
    assert_eq!(plain.stdout, b"readPacket\n");
    let empty = search(tmp.path(), &["--suggest", "--json", "1 2 3"]);
    assert_eq!(empty.status.code(), Some(1));
    assert_eq!(empty.stdout, b"[]\n");
    assert_eq!(
        search(tmp.path(), &["--suggest", "--stdin", query])
            .status
            .code(),
        Some(2)
    );
}

#[test]
fn cli_excerpts_are_exact_root_relative_and_explained() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let content = "π\r\nnoise\r\nalpha\r\nsourceMarker\r\nend";
    fs::create_dir(root.join("src")).unwrap();
    fs::write(root.join("src/a.lang"), content).unwrap();
    fs::write(root.join("elsewhere"), "sourceMarker").unwrap();
    fs::write(root.join("src/binary"), "sourceMarker\0bad").unwrap();
    let result = hits(search(
        root,
        &[
            "sourceMarker",
            "src",
            "--json",
            "--explain",
            "-n1",
            "--lines",
            "1",
        ],
    ));
    let [hit] = result.as_slice() else {
        panic!("{result:?}")
    };
    assert_eq!(hit["path"], "a.lang");
    assert_eq!(hit["content"], "sourceMarker\r\n");
    assert_eq!(hit["start"], 4);
    assert_eq!(hit["end"], 4);
    assert_eq!(hit["start_byte"], content.find("sourceMarker").unwrap());
    assert_eq!(hit["end_byte"], content.find("end").unwrap());
    assert_eq!(hit["scores"]["final_score"], hit["score"]);
    assert!(hit["scores"]["terms"].as_array().unwrap().len() >= 2);
    let output = search(root, &["sourceMarker", "src/a.lang", "-t1", "--lines", "1"]);
    assert_eq!(output.stdout, b"a.lang:4-4\nsourceMarker\r\n\n");
    let files = hits(search(
        root,
        &["-d", "src", "sourceMarker", "--json", "--files"],
    ));
    assert_eq!(files.len(), 1);
    assert_eq!(files[0]["path"], hit["path"]);
    assert!(files[0].get("content").is_none());
    assert!(files[0].get("scores").is_none());
}

#[test]
fn unicode_symbols_find_original_bytes_on_disk_and_in_cache() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::create_dir(root.join("src")).unwrap();
    let content = "// Δείγμα\r\nİsim_ÖğeParser\r\n数据_导出\r\nвыдача_заказов\n";
    fs::write(root.join("src/例.unknown"), content).unwrap();
    fs::write(root.join("src/other"), "parser\n").unwrap();
    for (query, line) in [
        ("δείγμα", 1),
        ("i\u{307}sim", 2),
        ("数据_导出", 3),
        ("导出", 3),
        ("ВЫДАЧА", 4),
    ] {
        let results = hits(search(
            root,
            &[query, "src", "--json", "--lines", "1", "--index-dir", "idx"],
        ));
        assert_eq!(results.len(), 1, "{query}");
        let hit = &results[0];
        assert_eq!(hit["path"], "例.unknown");
        assert_eq!(hit["start"], line, "{query}");
        assert_eq!(
            hit["content"],
            content.split_inclusive('\n').nth(line - 1).unwrap()
        );
    }
}

#[test]
fn explanations_preserve_keyword_and_declaration_weights() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::write(root.join("a.unknown"), "class PageRouter {}").unwrap();
    fs::write(root.join("b.unknown"), "x = PageRouter()").unwrap();
    for (query, identifier, declaration) in [
        ("class PageRouter", 1.20, 1.40),
        ("widget PageRouter", 1.20, 0.70),
        ("PageRouter", 1.90, 0.70),
        ("class\nPageRouter", 0.19, 0.70),
        ("src/PageRouter", 1.90, 0.70),
        ("class `PageRouter`", 4.75, 0.70),
    ] {
        let output = hits(search(root, &[query, ".", "--json", "--explain"]));
        let hit = output
            .iter()
            .find(|hit| hit["path"] == "a.unknown")
            .unwrap();
        let scores = &hit["scores"];
        let terms = scores["terms"].as_array().unwrap();
        let exact = terms
            .iter()
            .find(|term| term["term"] == "pagerouter")
            .unwrap();
        let fields = exact["matched_fields"].as_array().unwrap();
        let symbol = fields
            .iter()
            .find(|field| field["field"] == "symbols")
            .unwrap();
        assert!(
            (exact["query_weight"].as_f64().unwrap() - identifier).abs() < 1e-12,
            "{query}"
        );
        assert_eq!(symbol["field_weight"], declaration, "{query}");
        let sum = |rows: &[Value]| {
            rows.iter()
                .map(|row| row["contribution"].as_f64().unwrap())
                .sum::<f64>()
        };
        let total = sum(terms)
            + sum(scores["static_quality"].as_array().unwrap())
            + scores["positional_bonus"].as_f64().unwrap();
        assert!(
            (total - hit["score"].as_f64().unwrap()).abs() < 1e-10,
            "{query}"
        );
    }
}

#[test]
fn cold_warm_and_updated_results_match_direct_search() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::create_dir(root.join("src")).unwrap();
    let file = root.join("src/a.zz");
    fs::write(&file, "sourceMarker old\n").unwrap();
    fs::write(root.join("src/b.zz"), "small file\nsourceMarker\n").unwrap();
    let run = |flags: &[&str]| {
        let mut args = vec!["sourceMarker", "src", "--json", "--explain"];
        args.extend(flags);
        hits(search(root, &args))
    };
    let first = run(&["--no-cache"]);
    assert_eq!(run(&["--cache-dir", "cache", "--refresh-cache"]), first);
    assert_eq!(run(&["--index-dir", "cache"]), first);
    fs::write(&file, "sourceMarker new\n").unwrap();
    let second = run(&[]);
    assert_ne!(first, second);
    assert_eq!(run(&["--cache-dir", "cache"]), second);
    fs::write(&file, "sourceMarker\0new").unwrap();
    assert_eq!(run(&["--cache-dir", "cache"]), run(&[]));
    assert_eq!(run(&[]).len(), 1);
}

#[test]
fn feedback_explanations_reconstruct_the_requested_ranking() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    for (name, text) in [
        ("a", "next_token gamma"),
        ("b", "next_token gamma gamma"),
        ("c", "gamma"),
    ] {
        fs::write(root.join(name), text).unwrap();
    }
    let search_with = |explain: bool| {
        let mut args = vec!["next_token", "--json", "--feedback-expansion"];
        if explain {
            args.push("--explain");
        }
        hits(search(root, &args))
    };
    let mut explained = search_with(true);
    for row in &mut explained {
        let scores = row.as_object_mut().unwrap().remove("scores").unwrap();
        assert_eq!(scores["final_score"], row["score"]);
    }
    assert_eq!(search_with(false), explained);
}

#[test]
fn statuses_distinguish_misses_from_invalid_arguments() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::write(root.join("x"), "needle").unwrap();
    for query in [vec!["notfound"], vec!["-E", "notfound"]] {
        let out = search(root, &query);
        assert_eq!(out.status.code(), Some(1));
        assert!(out.stdout.is_empty());
    }
    let out = search(root, &["notfound", "--json"]);
    assert_eq!(out.status.code(), Some(1));
    assert_eq!(out.stdout, b"[]\n");
    for bad in [
        &["needle", "-n0"][..],
        &["needle", "--lines", "0"],
        &["needle", "--explain"],
        &["needle", "x", "-d", "."],
        &["needle", "--files", "--lines", "3"],
        &["needle", "missing"],
        &["needle", "--cache-dir", "cache", "--no-cache"],
        &["-E", "("],
        &["-E", "needle", "-n", "3"],
        &["-E", "needle", "--files"],
    ] {
        let out = search(root, bad);
        assert_eq!(out.status.code(), Some(2), "{bad:?} {out:?}");
        assert!(!out.stderr.is_empty());
        assert!(out.stdout.is_empty());
    }
    let out = search(root, &["-E", "needle", "x"]);
    assert!(out.status.success(), "{out:?}");
}

#[test]
fn feature_export_preserves_query_and_pair_order_across_buffer_boundaries() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let src = root.join("src");
    fs::create_dir(&src).unwrap();
    for file in ["one.rs", "two.rs"] {
        fs::write(src.join(file), "fn retryQueue() {}").unwrap();
    }
    let examples = (0..11)
        .map(|i| {
            let query = if i == 4 {
                format!("retryQueue\n{}", "検索 ".repeat(2000))
            } else {
                "retryQueue".to_owned()
            };
            serde_json::json!({
                "query":query, "query_shape":"identifier", "narrative":"",
                "results":[
                    {"path":"one.rs", "content":"", "relevant":true, "rank":1},
                    {"path":"two.rs", "content":"", "relevant":true, "rank":2}
                ]
            })
        })
        .collect::<Vec<_>>();
    let data = serde_json::json!({"local_root":src, "examples":examples});
    fs::write(root.join("eval.json"), data.to_string()).unwrap();
    let mut args = vec![
        "--evaluate",
        "--eval-data",
        "eval.json",
        "--eval-format",
        "json",
    ];
    let plain = search(root, &args);
    assert!(plain.status.success(), "{plain:?}");
    args.extend(["--export-features", "features.jsonl"]);
    let exported = search(root, &args);
    assert!(exported.status.success(), "{exported:?}");
    assert_eq!(plain.stdout, exported.stdout);
    let bytes = fs::read_to_string(root.join("features.jsonl")).unwrap();
    assert!(bytes.ends_with('\n'));
    let rows: Vec<Value> = bytes
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), examples.len() * 3);
    for (i, triple) in rows.as_chunks::<3>().0.iter().enumerate() {
        assert!(
            triple
                .iter()
                .all(|r| r["query_id"] == format!("q{}", i + 1))
        );
        for (j, hit) in triple[..2].iter().enumerate() {
            assert_eq!(hit["kind"], "feature");
            assert_eq!(hit["query"], examples[i]["query"]);
            assert_eq!(hit["rank"], j + 1);
        }
        assert_eq!(triple[2]["kind"], "pairwise_preference");
        assert_eq!(triple[2]["preferred_doc"], "one.rs");
        assert_eq!(triple[2]["dispreferred_doc"], "two.rs");
    }
}

#[test]
fn eval_passages_agree_with_search_and_omit_source() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::create_dir(root.join("src")).unwrap();
    fs::write(
        root.join("src/a.py"),
        "\n# private_code\nvalue = targetName()\n",
    )
    .unwrap();
    let payload = serde_json::json!({
        "local_root": root.join("src"),
        "examples": [
            {"query":"targetName","query_shape":"conceptual","narrative":"","results":[]},
            {"query":"nothinghere","query_shape":"conceptual","narrative":"","results":[]}
        ]
    });
    fs::write(root.join("eval.json"), payload.to_string()).unwrap();
    let out = search(
        root,
        &[
            "--evaluate",
            "--eval-data",
            "eval.json",
            "--eval-passages",
            "--eval-format",
            "json",
        ],
    );
    assert!(out.status.success(), "{out:?}");
    assert!(!String::from_utf8_lossy(&out.stdout).contains("private_code"));
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["corpus"]["indexed_documents"], 1);
    let hit = hits(search(root, &["targetName", "src", "--json"]))
        .pop()
        .unwrap();
    let predicted = &report["passages"][0][0];
    for key in ["start", "end", "start_byte", "end_byte"] {
        assert_eq!(predicted[key], hit[key]);
    }
    assert_eq!(report["passages"][1], serde_json::json!([]));
}

#[test]
fn eval_coverage_distinguishes_parent_ignores_from_skipped_sources() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::create_dir(root.join(".git")).unwrap();
    fs::write(root.join(".gitignore"), "target/\n").unwrap();
    fs::create_dir_all(root.join("src/target")).unwrap();
    fs::write(root.join("src/target/a.rs"), "nested_unique_token").unwrap();
    fs::write(root.join("src/b.rs"), "other").unwrap();
    fs::write(root.join("src/binary"), b"bad\0data").unwrap();
    let payload = serde_json::json!({
        "local_root": root.join("src"),
        "examples": [
            {"query":"nested_unique_token","query_shape":"conceptual","narrative":"","results":[]}
        ]
    });
    fs::write(root.join("eval.json"), payload.to_string()).unwrap();
    for (respect, indexed, found) in [("true", 1, 0), ("false", 2, 1)] {
        let out = search(
            root,
            &[
                "--evaluate",
                "--eval-data",
                "eval.json",
                "--eval-format",
                "json",
                "--respect-gitignore",
                respect,
            ],
        );
        assert!(out.status.success(), "{out:?}");
        let report: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert!(report.get("passages").is_none());
        assert_eq!(
            report["corpus"],
            serde_json::json!({
                "indexed_documents": indexed, "skipped_documents": 1,
                "respect_gitignore": respect == "true",
            })
        );
        assert_eq!(
            report["file_retrieval"]["queries"][0]["retrieved_docs"]
                .as_array()
                .unwrap()
                .len(),
            found
        );
    }
}
