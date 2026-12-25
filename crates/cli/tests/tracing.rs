//! Checks that tracing keeps results the same and source text private.

#![cfg(feature = "tracing")]

use std::{fs, process::Command};

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn only_complete_small_ranked_groups_share_a_projection() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let record = "\"private_query\"\n";
    fs::create_dir(root.join("src")).unwrap();
    fs::write(root.join("src/file"), "private_query").unwrap();
    for (input, options, projected) in [
        (record.repeat(2), &[][..], true),
        (record.repeat(129), &[], false),
        (record.trim().to_owned(), &[], false),
        (record.to_owned(), &["--feedback-expansion"], false),
        (record.to_owned(), &["--index-dir", "cache"], false),
        (record.to_owned(), &["-r", "cosim"], false),
    ] {
        let path = root.join("input");
        fs::write(&path, &input).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_rr"))
            .current_dir(root)
            .env("RR_TRACE", "info")
            .args(["-d", "src", "--batch"])
            .args(options)
            .stdin(fs::File::open(&path).unwrap())
            .output()
            .unwrap();
        let log = std::str::from_utf8(&output.stderr).unwrap();
        assert!(output.status.success(), "{log}");
        assert_eq!(log.contains("projected buffered batch"), projected);
        assert!(!log.contains("private_query"));
        assert_eq!(
            output.stdout.split_inclusive(|b| *b == b'\n').count(),
            input.lines().count()
        );
    }
}

#[test]
fn enabling_phase_metrics_preserves_results_and_keeps_source_private() {
    let root = tempfile::tempdir().unwrap();
    let name = "unpublished_module.xyz";
    let term = "sensitive_query_value";
    fs::write(root.path().join(name), format!("{term} other_source_text")).unwrap();
    let search = |args: &[&str], level: &str| {
        Command::new(env!("CARGO_BIN_EXE_rr"))
            .env("RR_TRACE", level)
            .arg("-d")
            .arg(root.path())
            .args(args)
            .arg(term)
            .output()
            .unwrap()
    };
    let normal = search(&[], "");
    assert!(normal.status.success());
    assert!(normal.stderr.is_empty());
    for output in [search(&["--trace"], ""), search(&[], "trace")] {
        assert!(output.status.success());
        assert_eq!(normal.stdout, output.stdout);
        let log = std::str::from_utf8(&output.stderr).unwrap();
        for phase in [
            "rr.index.build",
            "rr.walk",
            "rr.query.code",
            "rr.rank",
            "files=1",
            "time.busy",
            "top_n=10",
        ] {
            assert!(log.contains(phase), "missing {phase} in {log}");
        }
        for private in [
            name,
            term,
            "other_source_text",
            root.path().to_str().unwrap(),
        ] {
            assert!(!log.contains(private));
        }
    }
    let output = search(&["regex", "--trace"], "");
    assert!(output.status.success());
    let log = std::str::from_utf8(&output.stderr).unwrap();
    assert!(log.contains("rr.regex.scan"));
    assert!(!log.contains(term));
}
