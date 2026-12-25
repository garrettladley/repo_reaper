set minimum-version := '1.55.0'
set shell := ["bash", "-euo", "pipefail", "-c"]
set script-interpreter := ["bash", "-euo", "pipefail"]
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

# run everything a merge requires, one stage at a time because fuzzing uses every core
[group("ci")]
ci: check verify fuzz::all

# run the checks in the CI workflow, without the slower proofs and fuzzing
[group("ci")]
[parallel]
check: fmt-check lint test doctest doc-check deny py-fmt-check py-lint py-test py-typecheck bench::replay

# check the Verus and Lean proofs and run their mutation tests
[group("ci")]
[parallel]
verify: verus::check aeneas::check

# check formatting
[group("ci")]
fmt-check:
    cargo +nightly fmt --all -- --check
    cargo +nightly fmt --manifest-path fuzz/Cargo.toml -- --check

# run clippy on the workspace and the fuzz targets with warnings as errors
[group("ci")]
lint:
    cargo clippy --workspace --all-targets --all-features -- -D warnings
    cargo clippy --locked --manifest-path fuzz/Cargo.toml --all-targets --all-features -- -D warnings

# run all workspace tests except doctests, with warnings as errors: just test -- --nocapture
[env("CARGO_BUILD_WARNINGS", "deny")]
[group("ci")]
test *ARGS:
    cargo test --workspace --lib --bins --tests --examples "$@"

# run the examples in the documentation, with warnings as errors
[env("CARGO_BUILD_WARNINGS", "deny")]
[group("ci")]
doctest *ARGS:
    cargo test --workspace --doc "$@"

# check public API examples in all libraries or one crate, e.g. just doc-check ranking
[group("ci")]
doc-check crate="":
    uv run --locked --no-dev -m verification.doc_check "$1"

# check dependency licenses, sources, bans and advisories, and the fuzz targets' sources and advisories
[group("ci")]
deny:
    cargo deny check
    cargo deny --manifest-path fuzz/Cargo.toml check advisories sources

# check advisories only, as the scheduled audit does
[group("ci")]
audit:
    cargo deny check advisories
    cargo deny --manifest-path fuzz/Cargo.toml check advisories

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
    uv run --locked pytest

# type check Python
[group("python")]
py-typecheck:
    uv run --locked ty check

# format with nightly, which rustfmt.toml needs
fmt:
    cargo +nightly fmt --all
    cargo +nightly fmt --manifest-path fuzz/Cargo.toml

# compile the workspace
build:
    cargo build --workspace

# run one crate's tests: just test-crate ranking
test-crate crate *ARGS:
    cargo test -p "repo-reaper-$1" "${@:2}"

# score a fresh seeded corpus, e.g. just eval --ranking-algorithm bm25f
[script]
eval *ARGS:
    mkdir -p target
    work="$(mktemp -d target/eval.XXXXXXXX)"
    trap 'rm -rf -- "$work"' EXIT
    just bench corpus "$work/corpus" >&2
    cargo run --locked --release -p repo-reaper-cli --bin rr -- --evaluate --eval-data "$work/corpus/eval.json" "$@"
