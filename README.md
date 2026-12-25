<h1 align="center">repo_reaper</h1>

<br />

<div align="center">
  <!-- Github Actions -->
  <a href="https://github.com/garrettladley/repo_reaper/actions/workflows/general.yml">
    <img src="https://github.com/garrettladley/repo_reaper/actions/workflows/general.yml/badge.svg"
      alt="General Workflow status" />
  </a>
  <a href="https://github.com/garrettladley/repo_reaper/actions/workflows/security_audit.yml">
    <img src="https://github.com/garrettladley/repo_reaper/actions/workflows/security_audit.yml/badge.svg"
      alt="Security Audit Workflow status" />
  </a>
</div>

Search a local repository by issue description, identifier, path or regex.

```sh
cargo build --release -p repo-reaper-cli --bin rr
target/release/rr 'where do we rank source files' crates
target/release/rr 'rank_with_explanations' crates -n 3 --json --explain
target/release/rr regex 'fn (rank|score)' crates
```

Ranked search returns the best excerpt from each of the top 10 files. Omit the
query for an interactive session. Exit codes are 0 for hits, 1 for no results and
2 for errors. See `rr --help` for rankers, output formats and line budgets.

JSON line numbers are 1-based and inclusive. Byte offsets are 0-based and
end-exclusive.

## Many searches

`--batch` reads one JSON string per line and writes one JSON array per query, in
order. It also works with `regex`. Restart it after editing files.

```sh
printf '%s\n' '"find ranker"' '"error\nat src/main.rs:10"' | target/release/rr --batch -d crates
```

`--index-dir` saves the ranked index between runs. Each search still checks for
changed files.

```sh
target/release/rr --index-dir target/index 'order status' crates
```

Add `--frozen-index` to skip that check on a checkout that never changes. Rankings
then describe the last saved snapshot.

## With ripgrep

Rank the lines or files that ripgrep finds. Run both commands from the same directory.

```sh
rg --json -C 3 -F 'doc_freq' crates | target/release/rr --stdin 'weight rare terms' crates
rg -l -0 -F 'doc_freq' crates | target/release/rr --paths0 'weight rare terms' crates
```

`--stdin` ranks only the supplied lines and `--paths0` reads the whole files.
`--rg-json FILE` searches the directory too. To get search strings from an issue:

```sh
target/release/rr --suggest 'Handle readPacket errors in parse_header'
```

## Development

Run `just` to list the available recipes.

| Command | Checks |
| --- | --- |
| `just ci` | Formatting, lints, tests, benchmark tools, seeded replay and dependencies |
| `just verify` | Verus and Lean proofs of the planning, search and posting kernels |
| `just verify-all` | The proofs, plus checks that they reject known bugs |
| `just fuzz ranked_files 60` | One fuzz target for 60 seconds |
| `just fuzz-all 60` | Every fuzz target for 60 seconds each |

GitHub Actions runs these same recipes. To add a check, add it to `test-all`,
`verify` or `verify-mutants` in the [justfile](justfile). To add a fuzz target, add
it to `fuzz/Cargo.toml`. Neither needs a workflow change.

Regex search must find every match. Ranked search must return the same order as
scoring and sorting every candidate. The tests, fuzzers and proofs check these
rules. The proofs cover specific kernels, not the whole program.

Build with `--features tracing` and pass `--trace` to log phase timings to stderr.
To measure speed and search quality, see [benchmarks](benchmarks/README.md).
