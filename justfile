set shell := ["bash", "-euo", "pipefail", "-c"]
set positional-arguments

# benchmarks, seeded replays and generated corpora
mod bench 'benchmarks'

# fuzz targets
mod fuzz

# Verus proofs of the planner, position, search and text kernels
mod verus 'verification/verus'

# Lean proofs of the posting-list kernel
mod aeneas 'verification/aeneas'

[private]
default:
    @just --list --list-submodules

# run the checks in the CI workflow
[group("ci")]
ci: fmt-check lint test doc-check deny py-fmt-check py-lint py-test py-typecheck bench::replay

# check the Verus and Lean proofs and run their mutation tests
[group("ci")]
verify: verus::check aeneas::check

# check formatting
[group("ci")]
fmt-check:
    cargo +nightly fmt --all -- --check

# run clippy with all workspace lints as errors
[group("ci")]
lint:
    cargo clippy --workspace --all-targets --all-features -- -D warnings

# run all workspace tests with warnings as errors: just test -- --nocapture
[env("CARGO_BUILD_WARNINGS", "deny")]
[group("ci")]
test *ARGS:
    cargo test --workspace "$@"

# check public API examples in all libraries or one crate, e.g. just doc-check ranking
[group("ci")]
doc-check crate="":
    uv run --locked --no-dev -m verification.doc_check "$1"

# check dependency licenses, sources, bans and advisories
[group("ci")]
deny:
    cargo deny check

# check advisories only, as the scheduled audit does
[group("ci")]
audit:
    cargo deny check advisories

# print a recipe's dependencies as JSON, the job matrix the workflows run
[group("ci")]
@matrix recipe:
    just --dump --dump-format json | jq -ce --arg recipe "$1" '[.recipes[$recipe].dependencies[] | if .arguments == [] then .recipe else error("\(.recipe) needs a recipe of its own to pass arguments") end]'

# format Python
[group("python")]
py-fmt:
    uv run --locked ruff format

# check Python formatting
[group("python")]
py-fmt-check:
    uv run --locked ruff format --check

# lint Python
[group("python")]
py-lint:
    uv run --locked ruff check

# run benchmark and verification tests
[group("python")]
py-test:
    uv run --locked -m unittest discover

# type check Python
[group("python")]
py-typecheck:
    uv run --locked ty check

# format with nightly, which rustfmt.toml needs
fmt:
    cargo +nightly fmt --all

# compile the workspace
build:
    cargo build --workspace

# run one crate's tests: just test-crate ranking
test-crate crate *ARGS:
    cargo test -p "repo-reaper-$1" "${@:2}"

# score a fresh seeded corpus, e.g. just eval --ranking-algorithm bm25f
eval *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p target
    work="$(mktemp -d target/eval.XXXXXXXX)"
    trap 'rm -rf -- "$work"' EXIT
    just bench corpus "$work/corpus" >&2
    cargo run --locked --release -p repo-reaper-cli --bin rr -- --evaluate --eval-data "$work/corpus/eval.json" "$@"
