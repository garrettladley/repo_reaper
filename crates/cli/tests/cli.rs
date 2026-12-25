//! Checks the command line surface: help, version, structured output in every mode, and the
//! errors that point at the fix.

mod common;
use std::fs;

use common::run;
use serde_json::Value;

fn text(bytes: &[u8]) -> &str {
    std::str::from_utf8(bytes).unwrap()
}

#[test]
fn short_help_is_a_summary_and_long_help_documents_output_and_exit_codes() {
    let dir = tempfile::tempdir().unwrap();
    let short = run(dir.path(), &["-h"], "");
    let long = run(dir.path(), &["--help"], "");
    assert_eq!(short.status.code(), Some(0));
    assert_eq!(long.status.code(), Some(0));
    let (short, long) = (text(&short.stdout), text(&long.stdout));

    assert!(short.contains("Examples:"), "{short}");
    assert!(!short.contains("--eval-workdir"), "{short}");
    assert!(!short.contains("Exit status:"), "{short}");
    for section in [
        "Output:",
        "Ripgrep input:",
        "Persistent index:",
        "Evaluation:",
    ] {
        assert!(long.contains(section), "{section}: {long}");
    }
    for detail in [
        "Exit status:",
        "JSON output:",
        "--eval-workdir",
        "bm25-proximity:",
    ] {
        assert!(long.contains(detail), "{detail}: {long}");
    }
    // Replaced spellings still parse but are not advertised, and there are no subcommands
    // to take words away from queries.
    assert!(!long.contains("--respect-gitignore"), "{long}");
    assert!(!long.contains("Commands:"), "{long}");
}

#[test]
fn regex_text_output_is_grep_style() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.rs"), "fn one() {}\nfn two(\n  x) {}\n").unwrap();
    let out = run(dir.path(), &["-E", r"two\(\n *x"], "");
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    assert_eq!(text(&out.stdout), "./a.rs:2:two(\n./a.rs:3:  x\n");

    // -e takes a pattern that starts with a dash, and several -e match any of them.
    let out = run(dir.path(), &["-E", "-e", "one", "-e", "-?two", "a.rs"], "");
    assert_eq!(text(&out.stdout), "a.rs:1:one\na.rs:2:two\n", "{out:?}");
}

#[test]
fn interactive_sessions_keep_prompts_off_stdout() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.rs"), "fn needle() {}\n").unwrap();
    let out = run(dir.path(), &[], "needle\n\nwebsocket\n");
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    let stdout = text(&out.stdout);
    assert!(stdout.starts_with("a.rs score="), "{stdout}");
    assert!(!stdout.contains("query>"), "{stdout}");
    assert!(!stdout.contains("notice"), "{stdout}");
    assert!(text(&out.stderr).contains("no results found"), "{out:?}");
}

#[test]
fn interactive_feedback_uses_terms_from_the_first_result() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("auth_session.txt"), "unrelated").unwrap();
    fs::write(dir.path().join("session.txt"), "renew").unwrap();
    let out = run(dir.path(), &["--feedback-expansion"], "auth\n");
    assert!(out.status.success(), "{out:?}");
    let mut hits = text(&out.stdout).lines();
    assert!(hits.next().unwrap().starts_with("auth_session.txt score="));
    assert!(hits.next().unwrap().starts_with("session.txt score="));
}

#[cfg(feature = "tracing")]
#[test]
fn interactive_search_traces_the_limit_without_the_query() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("file"), "private_query").unwrap();
    let out = run(dir.path(), &["--trace", "-n2"], "private_query\n");
    assert!(out.status.success(), "{out:?}");
    let log = text(&out.stderr);
    assert!(log.contains("rr.search{top_n=2}"), "{log}");
    assert!(!log.contains("private_query"), "{log}");
}

#[test]
fn completions_are_served_from_the_environment() {
    let dir = tempfile::tempdir().unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_rr"))
        .current_dir(dir.path())
        .env("COMPLETE", "fish")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    assert!(text(&out.stdout).contains("complete"), "{out:?}");

    // The script asks rr for candidates as the user types.
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_rr"))
        .current_dir(dir.path())
        .env("COMPLETE", "fish")
        .args(["--", "rr", "--ranking-algorithm", "bm"])
        .output()
        .unwrap();
    let candidates = text(&out.stdout);
    assert!(candidates.contains("bm25-proximity"), "{candidates}");
}

#[test]
fn version_names_the_program_as_it_is_typed() {
    let dir = tempfile::tempdir().unwrap();
    let out = run(dir.path(), &["--version"], "");
    assert!(text(&out.stdout).starts_with("rr "), "{out:?}");
}

#[test]
fn stats_print_json_on_request_and_keep_stdout_for_data() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.rs"), "fn needle() { needle(); }\n").unwrap();

    let out = run(dir.path(), &["--stats", "--json", "-n", "1"], "");
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    assert!(out.stderr.is_empty(), "{out:?}");
    let stats: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(stats["document_count"], 1);
    assert_eq!(stats["high_frequency_terms"].as_array().unwrap().len(), 1);

    let out = run(dir.path(), &["--stats"], "");
    assert!(text(&out.stdout).starts_with("documents: 1\n"), "{out:?}");
}

#[test]
fn no_gitignore_matches_the_replaced_boolean_flag() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir(root.join(".git")).unwrap();
    fs::write(root.join(".gitignore"), "ignored.rs\n").unwrap();
    fs::write(root.join("ignored.rs"), "fn needle() {}\n").unwrap();

    let paths = |args: &[&str]| {
        let out = run(root, args, "");
        let hits: Vec<Value> = serde_json::from_slice(&out.stdout).unwrap();
        hits.len()
    };
    assert_eq!(paths(&["--json", "-l", "needle"]), 0);
    for flag in [
        &["--no-gitignore"][..],
        &["--no-ignore"],
        &["--respect-gitignore", "false"],
    ] {
        assert_eq!(paths(&[flag, &["--json", "-l", "needle"]].concat()), 1);
        let regex = run(root, &[&["-E", "--json", "needle"], flag].concat(), "");
        let hits: Vec<Value> = serde_json::from_slice(&regex.stdout).unwrap();
        assert_eq!(hits.len(), 1, "{flag:?}");
    }
}

#[test]
fn errors_say_how_to_fix_the_command() {
    let dir = tempfile::tempdir().unwrap();
    for (args, expected) in [
        (
            &["rgex", "fn"][..],
            "tip: to search with a regular expression",
        ),
        (
            &["regex", "fn"],
            "tip: to search with a regular expression, run: rr -E",
        ),
        (
            &["regex", "fn", "src", "x"],
            "the regex command is now the -E flag",
        ),
        (&["-E", "fn", "-n", "3"], "cannot be used with"),
        (&["--json"], "--json needs a QUERY"),
        (&["--eval-format", "json", "q"], "add --eval-data"),
        (&["-r", "bm26", "q"], "possible values: code,"),
    ] {
        let out = run(dir.path(), args, "");
        assert_eq!(out.status.code(), Some(2), "{args:?} {out:?}");
        assert!(out.stdout.is_empty(), "{args:?} {out:?}");
        assert!(text(&out.stderr).contains(expected), "{args:?} {out:?}");
    }
}

#[test]
fn generates_completions_and_a_man_page() {
    let dir = tempfile::tempdir().unwrap();
    for (kind, marker) in [
        ("complete-bash", "_rr()"),
        ("complete-zsh", "#compdef rr"),
        ("complete-fish", "complete -c rr"),
        ("man", ".TH rr 1"),
    ] {
        let out = run(dir.path(), &["--generate", kind], "");
        assert_eq!(out.status.code(), Some(0), "{kind}: {out:?}");
        assert!(text(&out.stdout).contains(marker), "{kind}");
    }
    let mixed = run(dir.path(), &["--generate", "man", "query"], "");
    assert_eq!(mixed.status.code(), Some(2));
}

#[test]
fn color_is_off_in_pipes_unless_forced() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.rs"), "fn needle() {}\n").unwrap();
    for args in [&["-l", "needle"][..], &["-E", "needle"]] {
        let plain = run(dir.path(), args, "");
        assert!(!plain.stdout.contains(&0x1b), "{args:?}");
        let forced = run(dir.path(), &[args, &["--color", "always"]].concat(), "");
        assert!(forced.stdout.contains(&0x1b), "{args:?}");
        assert_eq!(forced.status.code(), Some(0));
    }
}
