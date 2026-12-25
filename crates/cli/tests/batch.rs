//! Runs batch searches and compares each response with a separate search.

mod common;

use std::fs;

use common::run;

#[test]
fn each_response_matches_a_fresh_search_including_misses() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir(root.join("src")).unwrap();
    fs::write(root.join("src/a.abc"), "open_stream\nαβγ\r\n\n").unwrap();
    fs::write(root.join("src/b.def"), "updateRecord\nold message\n").unwrap();
    fs::write(
        root.join("src/c.rs"),
        "fn update_record() { open_stream(); } // old old message\n",
    )
    .unwrap();
    let queries = [
        "open_stream",
        "zzzznotfound",
        "updateRecord\nold message",
        "ΑΒΓ",
        "\"old message\"",
        "\"old old\" updateRecord",
        "open_stream",
    ];
    let input = queries
        .map(|q| serde_json::to_string(q).unwrap())
        .join("\r\n");
    for extra in [
        &["--explain"][..],
        &["--context-lines", "2"],
        &["-r", "bm25-proximity", "--explain"],
        &["-r", "bm25f", "--explain", "--query-expansion"],
        &["--feedback-expansion", "--explain"],
        &["--files", "--index-dir", "cache"],
        &["--index-dir", "cache", "--json", "--feedback-expansion"],
        &["-r", "cosim", "--files"],
    ] {
        let args = ["-d", "src"]
            .into_iter()
            .chain(extra.iter().copied())
            .collect::<Vec<_>>();
        let mut expected = Vec::new();
        for query in queries {
            let mut flags = args.clone();
            if !flags.contains(&"--json") {
                flags.push("--json");
            }
            flags.extend(["--", query]);
            let one = run(root, &flags, "");
            assert!(matches!(one.status.code(), Some(0 | 1)));
            expected.extend(one.stdout);
        }
        for end in ["", "\r\n"] {
            let out = run(
                root,
                &[args.as_slice(), &["--batch"]].concat(),
                &format!("{input}{end}"),
            );
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            assert_eq!(
                std::str::from_utf8(&out.stdout),
                std::str::from_utf8(&expected),
                "{extra:?}"
            );
        }
    }
}

#[test]
fn a_corrupt_block_in_a_later_query_rebuilds_before_answering() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir(root.join("src")).unwrap();
    fs::write(root.join("src/z"), "alpha omega").unwrap();
    let args = ["--batch", "-d", "src", "--index-dir", "cache"];
    let input = "\"omega\"\n\"alpha\"\n\"omega\"\n";
    let before = run(root, &args, input);
    assert!(before.status.success());
    let cache = root.join("cache/ranked.rr");
    let mut damaged = fs::read(&cache).unwrap();
    // alpha is the first block, directly after the magic bytes.
    damaged[8] ^= 0x80;
    fs::write(&cache, &damaged).unwrap();
    let mut frozen = args.to_vec();
    frozen.push("--frozen-index");
    let refused = run(root, &frozen, input);
    assert_eq!(refused.status.code(), Some(2));
    let first = before
        .stdout
        .split_inclusive(|b| *b == b'\n')
        .next()
        .unwrap();
    assert_eq!(refused.stdout, first);
    assert_eq!(fs::read(&cache).unwrap(), damaged);
    let after = run(root, &args, input);
    assert!(after.status.success());
    assert_eq!(after.stdout, before.stdout);
    assert_ne!(fs::read(cache).unwrap(), damaged);
}

#[test]
fn records_are_bounded_and_bad_input_stops_after_prior_responses() {
    let root = tempfile::tempdir().unwrap();
    let run_batch = |data: &str| run(root.path(), &["--batch", "-d", "missing"], data);
    let empty = run_batch("");
    assert!(empty.status.success());
    assert!(empty.stdout.is_empty());
    let bad = run(root.path(), &["--batch"], "\"missing\"\n123\n\"never\"\n");
    assert_eq!(bad.status.code(), Some(2));
    assert_eq!(bad.stdout, b"[]\n");
    assert!(String::from_utf8(bad.stderr).unwrap().contains("line 2"));
    let oversized = run(
        root.path(),
        &["--batch"],
        &format!("\"{}\"", "x".repeat((1 << 20) - 1)),
    );
    assert_eq!(oversized.status.code(), Some(2));
    assert!(oversized.stdout.is_empty());
}

#[test]
fn conflicting_input_modes_are_errors() {
    let root = tempfile::tempdir().unwrap();
    for args in [
        &["--batch", "query"][..],
        &["--batch", "--evaluate"],
        &["--batch", "--stats"],
        &["--batch", "--stdin"],
        &["--batch", "--rg-json", "-"],
        &["--batch", "regex", "x"],
        &["--files"],
        &["--json"],
        &["--explain", "one"],
    ] {
        assert_eq!(
            run(root.path(), args, "").status.code(),
            Some(2),
            "{args:?}"
        );
    }
}

#[test]
fn regex_batches_equal_direct_scans_including_fallbacks() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::create_dir(root.join("src")).unwrap();
    fs::create_dir(root.join(".git")).unwrap();
    fs::write(root.join(".gitignore"), "src/untracked\n").unwrap();
    fs::write(root.join("src/untracked"), "βeta\n").unwrap();
    fs::write(root.join("src/invalid"), [0xff, b'x']).unwrap();
    for i in 0..135 {
        let content = if i == 17 {
            String::from("βeta\n").repeat(2050)
        } else {
            format!("path{i}\r\nalpha βeta\nx\t\0\"{}\n", i % 5)
        };
        fs::write(root.join(format!("src/{i}\nfile")), content).unwrap();
    }
    let patterns = [
        "xyzNotPresent",
        r"(?i)βETA",
        "path1",
        r"βeta\nx\t",
        r"(?m)^$",
        "a|βeta",
        r"path[0-9]+",
        r"\x00",
        r"\b",
        "βeta",
        "βeta",
    ];
    let input = patterns
        .map(|q| serde_json::to_string(q).unwrap())
        .join("\r\n");
    for respect in ["true", "false"] {
        let out = run(
            root,
            &[
                "--respect-gitignore",
                respect,
                "regex",
                "--batch",
                "-d",
                "src",
            ],
            &input,
        );
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let mut expected = Vec::new();
        for pattern in patterns {
            let single = run(
                root,
                &[
                    "--respect-gitignore",
                    respect,
                    "regex",
                    "--json",
                    "--",
                    pattern,
                    "src",
                ],
                "",
            );
            assert!(matches!(single.status.code(), Some(0 | 1)));
            expected.extend_from_slice(&single.stdout);
        }
        assert_eq!(out.stdout.len(), expected.len());
        assert!(out.stdout == expected);
        assert_eq!(
            out.stdout.split(|&b| b == b'\n').count(),
            patterns.len() + 1
        );
    }
}

#[test]
fn regex_json_round_trips_exact_bytes_including_empty_matches() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let content = "α\nβ\r\n\"";
    fs::write(root.join("src"), content).unwrap();
    for pattern in ["α\nβ", "", "\"", r"(?m)^", r"\r\n"] {
        let out = run(root, &["regex", "--json", pattern, "src"], "");
        assert!(out.status.success());
        let hits: Vec<serde_json::Value> = serde_json::from_slice(&out.stdout).unwrap();
        assert!(!hits.is_empty());
        for row in hits {
            assert_eq!(row["path"], "src");
            let lo = row["start_byte"].as_u64().unwrap() as usize;
            let hi = row["end_byte"].as_u64().unwrap() as usize;
            assert_eq!(row["content"], content[lo..hi]);
            assert_eq!(row["start"], 1 + content[..lo].matches('\n').count());
            assert_eq!(row["end"], 1 + content[..hi].matches('\n').count());
        }
    }
}

#[test]
fn invalid_regex_stops_after_previous_complete_responses() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let invalid = run(
        root,
        &["regex", "--batch"],
        "\"missing\"\n\"(\"\n\"never\"\n",
    );
    assert_eq!(invalid.status.code(), Some(2));
    assert_eq!(invalid.stdout, b"[]\n");
    assert!(
        String::from_utf8(invalid.stderr)
            .unwrap()
            .contains("invalid regex pattern")
    );
    for flags in [
        &["regex", "--batch", "x"][..],
        &["regex"],
        &["regex", "--json", "("],
    ] {
        let out = run(root, flags, "");
        assert_eq!(out.status.code(), Some(2));
        assert!(out.stdout.is_empty());
    }
}
