#![cfg(feature = "tracing")]

use std::{fs, process::Command};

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
