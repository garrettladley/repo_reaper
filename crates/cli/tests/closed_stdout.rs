//! Checks that every mode stops cleanly when the reader of stdout goes away.

use std::{
    fs, io,
    io::{Read, Write},
    path::Path,
    process::{Command, Output, Stdio},
};

fn rr(root: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rr"));
    command
        .current_dir(root)
        .env_remove("RR_TRACE")
        .env("RAYON_NUM_THREADS", "2")
        .args(args);
    command
}

/// Runs `rr` with a stdout whose read end is closed before the process starts.
fn unread(root: &Path, args: &[&str]) -> Output {
    let (reader, writer) = io::pipe().unwrap();
    drop(reader);
    rr(root, args).stdout(writer).output().unwrap()
}

#[test]
fn searches_and_stats_succeed_quietly() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.rs"), "fn needle() {}\n").unwrap();
    for args in [&["needle"][..], &["regex", "needle"], &["--stats"]] {
        let out = unread(dir.path(), args);
        assert_eq!(out.status.code(), Some(0), "{args:?}: {out:?}");
        assert!(out.stderr.is_empty(), "{args:?}: {out:?}");
    }
}

#[test]
fn evaluation_succeeds_quietly_but_still_reports_regressions() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir(root.join("src")).unwrap();
    fs::write(root.join("src/a.rs"), "fn needle() {}\n").unwrap();
    let data = serde_json::json!({
        "local_root": root.join("src"),
        "examples": [{
            "query": "needle", "query_shape": "identifier", "narrative": "",
            "results": [{"path": "a.rs", "content": "", "relevant": true, "rank": 1}]
        }]
    });
    fs::write(root.join("eval.json"), data.to_string()).unwrap();
    let evaluate = ["--evaluate", "--eval-data", "eval.json", "--eval-format"];
    let report = rr(root, &[&evaluate[..], &["json"]].concat())
        .output()
        .unwrap();
    assert!(report.status.success(), "{report:?}");
    fs::write(root.join("baseline.json"), report.stdout).unwrap();

    let compare = ["--eval-compare", "baseline.json"];
    for format in ["pretty", "json"] {
        let base = [&evaluate[..], &[format]].concat();
        for args in [base.clone(), [&base[..], &compare].concat()] {
            let out = unread(root, &args);
            assert_eq!(out.status.code(), Some(0), "{args:?}: {out:?}");
            assert!(out.stderr.is_empty(), "{args:?}: {out:?}");
        }

        // A threshold of -1 counts unchanged metrics as regressions.
        let strict = ["--eval-regression-threshold=-1"];
        let out = unread(root, &[&base[..], &compare, &strict].concat());
        assert_eq!(out.status.code(), Some(2), "{format}: {out:?}");
        assert!(
            out.stderr.starts_with(b"rr: evaluation regressed"),
            "{format}: {out:?}"
        );
    }
}

#[test]
fn interactive_sessions_end_when_an_answer_cannot_be_printed() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.rs"), "fn needle() {}\n").unwrap();
    // A hit, a miss, an empty line and the end of input each print something different.
    for input in ["needle\n", "websocket\n", "\n", ""] {
        let mut child = rr(dir.path(), &[])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdout = child.stdout.take().unwrap();
        let mut prompt = [0; b"query> ".len()];
        stdout.read_exact(&mut prompt).unwrap();
        assert_eq!(&prompt, b"query> ");
        // The session is now waiting for input, so its next write finds the pipe closed.
        drop(stdout);
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(input.as_bytes()).unwrap();
        drop(stdin);
        let out = child.wait_with_output().unwrap();
        let log = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(0), "{input:?}: {log}");
        assert!(!log.contains("panicked"), "{input:?}: {log}");
    }
}
