//! Checks when ranked text is colored and that every other output is unchanged.

use std::{fs, path::Path, process::Output};

mod common;

fn rr(root: &Path, args: &[&str]) -> Output {
    let out = common::run(root, args, "");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

fn corpus() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let mut source = String::from("/*\n");
    for line in 0..40 {
        source.push_str(&format!(" * filler {line} fn fake() {{}}\n"));
    }
    source.push_str(" * the lighthouse keeper fn fake() {}\n */\nfn lighthouse() {}\n");
    fs::write(dir.path().join("keeper.rs"), source).unwrap();
    fs::write(dir.path().join("notes.toml"), "lighthouse = \"keeper\"\n").unwrap();
    dir
}

#[test]
fn piped_text_has_no_color_unless_asked() {
    let dir = corpus();
    let query = ["lighthouse keeper", "--lines", "3"];
    let piped = rr(dir.path(), &query);
    assert!(!piped.stdout.contains(&0x1b), "{piped:?}");
    let never = rr(dir.path(), &[&query[..], &["--color", "never"]].concat());
    assert_eq!(never.stdout, piped.stdout);
}

#[test]
fn json_is_identical_with_any_color_choice() {
    let dir = corpus();
    let plain = rr(dir.path(), &["lighthouse keeper", "--json"]);
    for when in ["always", "never", "auto"] {
        let colored = rr(
            dir.path(),
            &["lighthouse keeper", "--json", "--color", when],
        );
        assert_eq!(colored.stdout, plain.stdout, "--color {when}");
    }
}

#[test]
#[cfg(feature = "highlight")]
fn always_colors_an_excerpt_that_starts_inside_a_comment_as_comment() {
    let dir = corpus();
    let out = rr(
        dir.path(),
        &["lighthouse keeper", "--lines", "3", "--color", "always"],
    );
    let text = String::from_utf8(out.stdout).unwrap();
    let rust = text
        .split("\n\n")
        .find(|hit| hit.contains("keeper.rs"))
        .expect("keeper.rs is a hit");
    assert!(
        rust.starts_with("\x1b[36mkeeper.rs\x1b[0m\x1b[2m:"),
        "{rust:?}"
    );
    assert!(
        rust.contains("\x1b[2m * the lighthouse keeper fn fake() {}\x1b[0m\n"),
        "{rust:?}"
    );
    assert!(!rust.contains("\x1b[35mfn\x1b[0m \x1b[34mfake"), "{rust:?}");
}

#[test]
fn always_overrides_no_color_and_paths_without_a_grammar_stay_plain() {
    let dir = corpus();
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_rr"));
    let out = child
        .current_dir(dir.path())
        .env("NO_COLOR", "1")
        .env_remove("RR_TRACE")
        .args(["lighthouse keeper", "--color", "always"])
        .output()
        .unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    let toml = text
        .split("\n\n")
        .find(|hit| hit.contains("notes.toml"))
        .expect("notes.toml is a hit");
    assert_eq!(
        toml,
        "\x1b[36mnotes.toml\x1b[0m\x1b[2m:1-1\x1b[0m\nlighthouse = \"keeper\""
    );
}

#[test]
fn files_mode_colors_only_the_path() {
    let dir = corpus();
    let out = rr(
        dir.path(),
        &["lighthouse keeper", "--files", "--color", "always"],
    );
    let text = String::from_utf8(out.stdout).unwrap();
    for line in text.lines() {
        assert!(line.starts_with("\x1b[36m"), "{line:?}");
        assert!(line.contains("\x1b[0m score="), "{line:?}");
    }
}

#[test]
fn list_themes_prints_names_when_piped_and_previews_when_colored() {
    let dir = tempfile::tempdir().unwrap();
    let names = rr(dir.path(), &["--list-themes"]);
    let names = String::from_utf8(names.stdout).unwrap();
    assert_eq!(names.lines().next(), Some("ansi"));
    assert!(!names.contains('\x1b'), "{names:?}");
    let preview = rr(dir.path(), &["--list-themes", "--color", "always"]);
    let preview = String::from_utf8(preview.stdout).unwrap();
    for name in names.lines() {
        assert!(preview.contains(&format!("{name}\n\x1b[")), "{name}");
    }
}

#[test]
#[cfg(feature = "themes")]
fn theme_flag_and_environment_pick_a_palette_and_unknown_names_list_choices() {
    let dir = corpus();
    let header = |out: Output| {
        let text = String::from_utf8(out.stdout).unwrap();
        text.lines().next().unwrap().to_string()
    };
    let flag = rr(
        dir.path(),
        &[
            "lighthouse keeper",
            "--color",
            "always",
            "--theme",
            "dracula",
        ],
    );
    let dracula_path = "\x1b[38;5;117m";
    assert!(header(flag).starts_with(dracula_path));

    let mut env = std::process::Command::new(env!("CARGO_BIN_EXE_rr"));
    let out = env
        .current_dir(dir.path())
        .env("RR_THEME", "dracula")
        .env("COLORTERM", "truecolor")
        .args(["lighthouse keeper", "--color", "always"])
        .output()
        .unwrap();
    assert!(header(out).starts_with("\x1b[38;2;139;233;253m"));

    let unknown = common::run(dir.path(), &["lighthouse", "--theme", "missing"], "");
    assert_eq!(unknown.status.code(), Some(2));
    let stderr = String::from_utf8(unknown.stderr).unwrap();
    assert!(
        stderr.contains("dracula") && stderr.contains("--list-themes"),
        "{stderr}"
    );
}
