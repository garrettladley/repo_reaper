//! Checks ranking of ripgrep JSON piped to the command line.

mod common;
use std::{fs, process::Output};

use common::run;
use serde_json::{Value, json};

fn hits(result: Output) -> Vec<Value> {
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    serde_json::from_slice(&result.stdout).unwrap()
}

fn event(kind: &str, path: &str, line: usize, text: &str) -> String {
    format!(
        "{}\n",
        json!({"type":kind,"data":{"path":{"text":path},"line_number":line,"lines":{"text":text}}})
    )
}

#[test]
fn ranks_only_supplied_lines_and_never_invents_context() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::create_dir(root.join("src")).unwrap();
    let text = "alpha\nnot supplied\nπ\nalphaBeta\nmore\nprivate\n";
    fs::write(root.join("src/a.z"), text).unwrap();
    fs::write(root.join("src/b.z"), "alphaBeta alphaBeta alpha").unwrap();
    let query = [
        event("match", "src/a.z", 1, "alpha\n"),
        event("context", "src/a.z", 5, "more\n"),
        event("match", "src/a.z", 4, "alphaBeta\n"),
        event("context", "src/a.z", 3, "π\n"),
    ]
    .concat();
    let result = hits(run(
        root,
        &["--stdin", "--json", "alpha beta", "src"],
        &query,
    ));
    let [hit] = result.as_slice() else {
        panic!("{result:?}")
    };
    assert_eq!(hit["path"], "a.z");
    assert_eq!(hit["start"], 3);
    assert_eq!(hit["end"], 5);
    assert_eq!(hit["start_byte"], text.find('π').unwrap());
    assert_eq!(hit["end_byte"], text.find("private").unwrap());
    assert_eq!(hit["content"], "π\nalphaBeta\nmore\n");
    let not_supplied = run(root, &["--stdin", "--json", "private", "src"], &query);
    assert_eq!(not_supplied.status.code(), Some(1));
    assert_eq!(not_supplied.stdout, b"[]\n");
    let empty = run(root, &["--stdin", "--json", "x", "src"], "");
    assert_eq!(empty.status.code(), Some(1));
    assert_eq!(empty.stdout, b"[]\n");
}

#[test]
fn augmentation_respects_scope_and_does_not_poison_a_cached_index() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::create_dir(root.join(".git")).unwrap();
    fs::write(root.join(".gitignore"), "generated/\n").unwrap();
    fs::create_dir(root.join("src")).unwrap();
    fs::create_dir(root.join("src/generated")).unwrap();
    fs::write(root.join("src/a.src"), "needle\n").unwrap();
    fs::write(root.join("src/generated/b.src"), "needle\nignored line\n").unwrap();
    let query = event("match", "src/generated/b.src", 1, "needle\n");
    fs::write(root.join("events.jsonl"), &query).unwrap();
    let base = ["needle", "src", "--json", "--index-dir", "cache"];
    let augment = |input| {
        hits(run(
            root,
            &[&base[..], &["--rg-json", input]].concat(),
            &query,
        ))
    };
    let with_extra = augment("events.jsonl");
    assert_eq!(with_extra.len(), 2);
    assert_eq!(with_extra, augment("-"));
    assert_eq!(hits(run(root, &base, "")).len(), 1);
    let scope = run(root, &["needle", "src/a.src", "--stdin"], &query);
    assert_eq!(scope.status.code(), Some(2));
    let stale = event("match", "src/a.src", 1, "stale\n");
    assert_eq!(
        run(root, &["needle", "--stdin"], &stale).status.code(),
        Some(2)
    );
    fs::write(root.join("src/a.src"), "needle\n\0other").unwrap();
    let binary = event("match", "src/a.src", 1, "needle\n");
    assert_eq!(
        run(root, &["needle", "--stdin"], &binary).status.code(),
        Some(2)
    );
}

#[test]
fn rejects_mismatched_modes() {
    let tmp = tempfile::tempdir().unwrap();
    for args in [
        &["--stdin", "needle", "--rg-json", "-"][..],
        &["--stdin"],
        &["needle", "--stdin", "--index-dir", "cache"],
    ] {
        assert_eq!(run(tmp.path(), args, "").status.code(), Some(2));
    }
}

#[test]
fn prose_and_code_keep_the_same_exact_terms_and_phrase_positions() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let text = "header\nneedle in haystacks\nlast line\n";
    let mut events = String::new();
    for path in ["a.txt", "b.markdown", "c.src"] {
        fs::write(root.join(path), text).unwrap();
        events.push_str(&event("match", path, 2, "needle in haystacks\n"));
    }
    for query in ["needle", "\"needle in haystacks\""] {
        for (mode, input) in [("--no-cache", ""), ("--stdin", events.as_str())] {
            let results = hits(run(root, &[mode, "--json", "--lines", "1", query], input));
            assert_eq!(results.len(), 3, "{mode} {query}");
            for row in results {
                assert_eq!(row["content"], "needle in haystacks\n");
                assert_eq!(row["start"], 2);
                assert_eq!(row["end"], 2);
            }
        }
    }
}

#[test]
fn locations_apply_only_within_the_supplied_blocks() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::write(root.join("mod.lua"), "quasar\nhidden\nother\n").unwrap();
    let input = event("match", "mod.lua", 1, "quasar\n") + &event("match", "mod.lua", 3, "other\n");
    for (query, start, content) in [
        ("quasar mod.lua:3", 3, "other\n"),
        ("quasar mod.lua:2", 1, "quasar\n"),
    ] {
        let rows = hits(run(
            root,
            &["--stdin", "--json", "--lines", "1", query],
            &input,
        ));
        assert_eq!(rows[0]["content"], content);
        assert_eq!(rows[0]["start"], start);
    }
}

#[test]
fn preselected_windows_only_boost_explicit_phrases() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::write(root.join("a.py"), "quasar pulsar").unwrap();
    let input = event("match", "a.py", 1, "quasar pulsar");
    let bonus = |args: &[&str], data| {
        hits(run(root, args, data))[0]["scores"]["positional_bonus"]
            .as_f64()
            .unwrap()
    };
    assert!(bonus(&["--json", "--explain", "quasar pulsar"], "") > 0.0);
    assert_eq!(
        bonus(&["--stdin", "--json", "--explain", "quasar pulsar"], &input),
        0.0
    );
    assert_eq!(
        bonus(
            &["--stdin", "--json", "--explain", r#""quasar pulsar""#],
            &input
        ),
        2.0
    );
}

#[test]
fn phrase_and_proximity_evidence_cannot_cross_omitted_lines() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::write(root.join("a.py"), "quasar\nhidden\npulsar\n").unwrap();
    fs::write(root.join("b.py"), "quasar\npulsar\n").unwrap();
    let input = event("match", "a.py", 1, "quasar\n")
        + &event("match", "b.py", 2, "pulsar\n")
        + &event("match", "a.py", 3, "pulsar\n")
        + &event("match", "b.py", 1, "quasar\n");
    for algo in ["code", "bm25-proximity"] {
        let rows = hits(run(
            root,
            &[
                "--stdin",
                "--json",
                "--explain",
                "-r",
                algo,
                "\"quasar pulsar\"",
            ],
            &input,
        ));
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["path"], "b.py");
        assert!(rows[0]["scores"]["positional_bonus"].as_f64().unwrap() >= 2.0);
        assert_eq!(rows[1]["scores"]["positional_bonus"], 0.0);
    }
    let bigrams = hits(run(
        root,
        &[
            "--stdin",
            "--json",
            "-r",
            "bm25",
            "--n-grams",
            "2",
            "quasar pulsar",
        ],
        &input,
    ));
    assert_eq!(bigrams.len(), 1);
    assert_eq!(bigrams[0]["path"], "b.py");
}

#[test]
fn explicit_paths_rank_whole_files_once_in_a_stable_order() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::create_dir(root.join("src")).unwrap();
    fs::write(
        root.join("src/a b.z"),
        "probe\n".to_owned() + &"padding\n".repeat(50) + "parseRequest\n",
    )
    .unwrap();
    fs::write(root.join("src/-b.z"), "parseRequest\nprobe\n").unwrap();
    fs::write(root.join("outside.z"), "parseRequest\n").unwrap();
    for ranker in [
        "code",
        "bm25",
        "cosim",
        "bm25f",
        "bm25-proximity",
        "tfidf",
        "ql",
        "ql-jm",
    ] {
        let flags = ["-r", ranker, "--json", "--explain", "parseRequest", "src"];
        let expected = hits(run(root, &flags, ""));
        let args = [&["--paths0"][..], &flags].concat();
        let rows = hits(run(root, &args, "./src/a b.z\0src/-b.z\0src/a b.z\0"));
        assert_eq!(rows, expected, "{ranker}");
        assert_eq!(rows.len(), 2);
    }
    let only = hits(run(
        root,
        &["--paths0", "--json", "parseRequest"],
        "src/a b.z\0",
    ));
    assert_eq!(only.len(), 1);
    assert_eq!(only[0]["path"], "src/a b.z");
    assert_eq!(only[0]["end"], 52);
    assert!(
        only[0]["content"]
            .as_str()
            .unwrap()
            .contains("parseRequest")
    );
}

#[test]
fn paths_reject_invalid_input_without_returning_partial_results() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::create_dir_all(root.join("src/.git")).unwrap();
    fs::write(root.join("src/ok"), "probe").unwrap();
    fs::write(root.join("src/binary"), b"probe\0").unwrap();
    fs::write(root.join("src/.git/config"), "probe").unwrap();
    fs::write(root.join("outside"), "probe").unwrap();
    let args = ["--paths0", "--json", "probe", "src"];
    let empty = run(root, &args, "");
    assert_eq!(empty.status.code(), Some(1));
    assert_eq!(
        serde_json::from_slice::<Value>(&empty.stdout).unwrap(),
        json!([])
    );
    for invalid in [
        "src/nope\0",
        "src/binary\0",
        "src/../outside\0",
        "src/.git/config\0",
        "src\0",
        "src/ok",
        "\0",
    ] {
        let result = run(root, &args, &format!("src/ok\0{invalid}"));
        assert_eq!(result.status.code(), Some(2), "{invalid:?}");
        assert!(result.stdout.is_empty());
    }
    for other in [
        "--stdin",
        "--batch",
        "--suggest",
        "--index-dir=index",
        "--rg-json=-",
    ] {
        let output = run(root, &["--paths0", other, "probe"], "");
        assert_eq!(output.status.code(), Some(2), "{other}");
    }
}

#[cfg(unix)]
#[test]
fn paths_respect_symlink_targets_and_non_line_names() {
    use std::os::unix::fs::symlink;
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::create_dir(root.join("src")).unwrap();
    fs::write(root.join("src/two\nlines"), "probe").unwrap();
    fs::write(root.join("secret"), "probe").unwrap();
    symlink("../secret", root.join("src/out")).unwrap();
    symlink("two\nlines", root.join("src/alias")).unwrap();
    let args = ["--paths0", "--json", "probe", "src"];
    let rows = hits(run(root, &args, "src/alias\0src/two\nlines\0"));
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["path"], "two\nlines");
    let denied = run(root, &args, "src/out\0");
    assert_eq!(denied.status.code(), Some(2));
    assert!(denied.stdout.is_empty());
}
