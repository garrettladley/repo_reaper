# repo_reaper

[![CI](https://github.com/garrettladley/repo_reaper/actions/workflows/general.yml/badge.svg)](https://github.com/garrettladley/repo_reaper/actions/workflows/general.yml)
[![Security audit](https://github.com/garrettladley/repo_reaper/actions/workflows/security_audit.yml/badge.svg)](https://github.com/garrettladley/repo_reaper/actions/workflows/security_audit.yml)

Rank files in a local repository by issue description, identifier or path.
Use `rr -E` to print every match for a regular expression, as `grep -E` does.

```sh
cargo build --locked --release -p repo-reaper-cli --bin rr
target/release/rr 'where is the BM25 score computed' crates
target/release/rr 'rank_with_explanations' crates -n 3 --json --explain
target/release/rr -E 'fn (rank|score)' crates
```

Ranked search returns one excerpt per top file. Limit each excerpt with
`--lines` or share a line budget across results with `--context-lines`, or
print only paths and scores with `-l`. Omit the query to start an interactive
session. `rr -h` summarizes the options and `rr --help` describes every one,
with the JSON fields and exit codes.

Regex matches print as `PATH:LINE:TEXT`, like `grep -n -o`. Use `-e PATTERN`
for a query or pattern that starts with `-`, and repeat it to search for
several. `--json` works in every mode: ranked search, `-E`, `--suggest`,
`--stats` and `--eval-data`. In JSON, line numbers start at 1 and include the
last line. Byte offsets start at 0 and exclude the end offset. A single search
exits with 0 for hits, 1 for no results and 2 for errors.

Files that Git ignores are skipped. Pass `--no-gitignore` to include them.
Text output is colored on a terminal; set `NO_COLOR` or pass `--color never`
to turn it off. Excerpts in Rust, Python, JavaScript, TypeScript and Go are
syntax highlighted. Pick a palette with `--theme` or `RR_THEME`; the default,
`ansi`, uses the terminal's own colors, and `rr --list-themes --color always`
previews the rest. Highlighting and the extra palettes are the default
`highlight` and `themes` features; build with
`--no-default-features --features tree-sitter` to leave them out.

For shell completions, load them when the shell starts, for example
`echo 'source <(COMPLETE=zsh rr)' >> ~/.zshrc` or
`echo 'COMPLETE=fish rr | source' >> ~/.config/fish/config.fish`.
`rr --generate complete-bash` (or `-zsh`, `-fish`, `-powershell`, `-elvish`)
writes a fixed script instead, and `rr --generate man` prints a man page.

## Repeated searches

`rr --batch` and `rr -E --batch` read one JSON string per line and return
one array per query, in order. A miss produces `[]`. A successful batch exits
with 0 even if every query misses. Restart the batch after editing files.

```sh
printf '%s\n' '"find ranker"' '"error\nat src/main.rs:10"' | target/release/rr --batch -d crates
```

`--index-dir` saves the ranked index between runs. The next run checks for
changes before searching.

```sh
target/release/rr --index-dir target/index 'changed files cache snapshot' crates
```

Use `--frozen-index` only on an unchanged checkout. It skips the scan and
ranks files using the last saved snapshot.

## With ripgrep

Run ripgrep and `rr` from the same directory so both resolve paths the same way.

```sh
rg --json -C 3 -F 'doc_freq' crates | target/release/rr --stdin 'weight rare terms' crates
rg -l -0 -F 'doc_freq' crates | target/release/rr --paths0 'weight rare terms' crates
```

`--stdin` ranks only the supplied lines and `--paths0` reads the whole files.
`--rg-json FILE` also searches the directory. Use `--suggest` to extract search
strings from an issue without opening the repository.

```sh
target/release/rr --suggest 'Handle readPacket errors in parse_header'
```

## Development

Run `just` to list the recipes. `just ci` runs everything a
merge requires: `just check`, `just verify` and `just fuzz all`. Use
`just check` for a faster pass without the proofs and fuzzing.

Install [uv](https://docs.astral.sh/uv/) for the Python tools and ripgrep for
the integration tests. Run `just py-fmt` to format Python and
`just py-fmt-check py-lint py-test py-typecheck` to run the Python checks.

To see what each crate does, run

```sh
cargo metadata --no-deps --format-version 1 | jq -r '.packages[] | "\(.name): \(.description)"'
```

The tests compare regex results with a direct scan and ranked results with
a full sort. `just verify` checks individual kernels with Verus and Lean and
tests whether the proofs reject deliberately faulty variants.

Build with `--features tracing` and pass `--trace` to log phase timings to stderr.
To measure speed and search quality, see [benchmarks](benchmarks/README.md).
