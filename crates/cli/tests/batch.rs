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
        let out = run(root, &[args.as_slice(), &["--batch"]].concat(), &input);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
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
        assert_eq!(
            String::from_utf8(out.stdout).unwrap(),
            String::from_utf8(expected).unwrap()
        );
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
    let bad = run(root.path(), &["--batch"], "\"missing\"\n123\n\"never\"");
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
