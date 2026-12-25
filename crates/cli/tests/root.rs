//! Checks that a search root that cannot be read is an error, not an empty result.

mod common;
use std::{fs, path::Path};

use common::run;

fn assert_rejected(cwd: &Path, args: &[&str], reason: &str) {
    // A batch opens the root for its first request.
    let input = if args.contains(&"--batch") {
        "\"needle\"\n"
    } else {
        ""
    };
    let out = run(cwd, args, input);
    assert_eq!(out.status.code(), Some(2), "{args:?} {out:?}");
    assert!(out.stdout.is_empty(), "{args:?} {out:?}");
    let stderr = String::from_utf8(out.stderr).unwrap();
    // The message names the root, so a script can tell which argument was wrong.
    assert!(
        stderr.starts_with("rr: invalid search root '"),
        "{args:?} {stderr}"
    );
    assert!(
        stderr.contains(&format!("': {reason}")),
        "{args:?} {stderr}"
    );
}

fn assert_every_walk_rejects(cwd: &Path, root: &str, reason: &str) {
    for args in [
        &["-E", "needle", root][..],
        &["-E", "needle", "-d", root],
        &["-E", "--json", "needle", root],
        &["-E", "--json", "-e", "needle", root],
        &["-E", "--batch", "-d", root],
        &["--batch", "-d", root],
        &["--stats", "-d", root],
        &["needle", root],
        &["needle", root, "--json", "--index-dir", "cache"],
        &["-d", root],
    ] {
        assert_rejected(cwd, args, reason);
    }
    let corpus = serde_json::json!({"local_root": cwd.join(root), "examples": []});
    fs::write(cwd.join("eval.json"), corpus.to_string()).unwrap();
    assert_rejected(cwd, &["--evaluate", "--eval-data", "eval.json"], reason);
}

#[test]
fn a_missing_root_is_an_error_in_every_mode() {
    let tmp = tempfile::tempdir().unwrap();
    assert_every_walk_rejects(tmp.path(), "missing", "No such file or directory");
}

#[cfg(unix)]
#[test]
fn an_unreadable_root_is_an_error_but_an_empty_one_is_a_miss() {
    use std::os::unix::fs::PermissionsExt;
    let tmp = tempfile::tempdir().unwrap();
    let cwd = tmp.path();
    fs::create_dir(cwd.join("dir")).unwrap();
    fs::write(cwd.join("file"), "needle").unwrap();
    for root in ["dir", "file"] {
        let path = cwd.join(root);
        let readable = fs::metadata(&path).unwrap().permissions();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o000)).unwrap();
        // Permissions do not bind a privileged user.
        if fs::File::open(&path).is_err() {
            assert_every_walk_rejects(cwd, root, "Permission denied");
        }
        fs::set_permissions(&path, readable).unwrap();
    }
    let miss = run(cwd, &["-E", "needle", "dir"], "");
    assert_eq!(miss.status.code(), Some(1));
    assert!(miss.stderr.is_empty());
}
