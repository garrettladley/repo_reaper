# repo_reaper

[![CI](https://github.com/garrettladley/repo_reaper/actions/workflows/general.yml/badge.svg)](https://github.com/garrettladley/repo_reaper/actions/workflows/general.yml)
[![Security audit](https://github.com/garrettladley/repo_reaper/actions/workflows/security_audit.yml/badge.svg)](https://github.com/garrettladley/repo_reaper/actions/workflows/security_audit.yml)

Rank files in a local repository by issue description, identifier or path.
Use `rr regex` to print every match for a regular expression.

```sh
cargo build --locked --release -p repo-reaper-cli --bin rr
target/release/rr 'where is the BM25 score computed' crates
target/release/rr 'rank_with_explanations' crates -n 3 --json --explain
target/release/rr regex 'fn (rank|score)' crates
```

Ranked search returns one excerpt per top file. Limit each excerpt with
`--lines` or share a line budget across results with `--context-lines`.
Omit the query to start an interactive session.

On a terminal, excerpts are syntax highlighted for Rust, Python, JavaScript,
TypeScript and Go. Pipes, `--json` and `--batch` stay plain. Set `NO_COLOR` or
pass `--color never` to turn color off, or `--color always` to keep it in a
pipe. Pick a palette with `--theme` or `RR_THEME`. The default, `ansi`, uses
the terminal's own colors. `--list-themes` shows a sample hit in each.

```sh
target/release/rr --list-themes --color always
RR_THEME=catppuccin-mocha target/release/rr 'where is the BM25 score computed' crates
```

Highlighting and the extra palettes are the `highlight` and `themes` features,
both on by default. Build with `--no-default-features --features tree-sitter`
to leave them out.

A single search exits with 0 for hits, 1 for no results and 2 for errors.
In JSON, line numbers start at 1 and include the last line. Byte offsets
start at 0 and exclude the end offset.

## Repeated searches

`rr --batch` and `rr regex --batch` read one JSON string per line and return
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

Run `just` to list the recipes. Pull requests run `just ci`, `just verify` and
each target listed by `just fuzz targets`.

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
