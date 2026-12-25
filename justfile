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

# run every CI check. GitHub runs each dependency as its own job
[group("ci")]
ci: fmt-check lint test doc-check deny bench::check bench::replay

# run every proof and mutation check. GitHub runs each dependency as its own job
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

# require docs and a runnable example on every public item: just doc-check ranking
[group("ci")]
doc-check crate="":
    #!/usr/bin/env bash
    set -euo pipefail
    crates=({{ if crate == "" { "$(ls crates)" } else { crate } }})
    if grep -nE '^ *doctest *= *false' crates/*/Cargo.toml; then
        echo "error: doctests must stay enabled" >&2
        exit 1
    fi
    if grep -rnE '//[/!] *(```|~~~).*(ignore|no_run)' crates/*/src; then
        echo "error: examples must run" >&2
        exit 1
    fi
    # Nightly can write the docs as JSON. rustdoc's own missing example lint
    # skips items re-exported from private modules, so check the JSON instead.
    RUSTDOCFLAGS="-Zunstable-options --output-format json -Dmissing_docs -Dwarnings" \
        cargo +nightly doc --locked --no-deps --all-features "${crates[@]/#/-prepo-reaper-}" --target-dir target/doc-check
    missing=""
    for crate in "${crates[@]}"; do
        missing+="$(jq -r '
            def has_example:
                [(.docs // "") | splits("(^|\n) *(```|~~~)")] as $parts
                | any(range(1; $parts | length; 2); $parts[.] | split("\n")[0]
                    | test("^[ ,]*((rust|should_panic|compile_fail|standalone_crate|edition[0-9]+)[ ,]*)*$"));
            .index as $items
            # Methods in trait impls share the docs of the trait.
            | ([$items[].inner.impl? // empty | select(.trait != null) | .items[] | {key: tostring, value: true}]
                | from_entries) as $inherited
            | $items[.root | tostring], ($items[]
                | select(.inner | has("struct") or has("enum") or has("union") or has("trait") or has("function") or has("macro"))
                | select($inherited[.id | tostring] | not))
            | select(has_example | not)
            | "\(.span.filename):\(.span.begin[0]): \(.name)\n"
        ' "target/doc-check/doc/repo_reaper_${crate//-/_}.json")"
    done
    if [[ -n "$missing" ]]; then printf 'error: public items without an example:\n%s\n' "$missing" >&2; exit 1; fi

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

# format with nightly, which rustfmt.toml needs
fmt:
    cargo +nightly fmt --all

# compile the workspace
build:
    cargo build --workspace

# run one crate's tests: just test-crate ranking
test-crate crate *ARGS:
    cargo test -p "repo-reaper-$1" "${@:2}"

# evaluate ranking on this repository: just eval --ranking-algorithm bm25f
eval *ARGS:
    cargo run -p repo-reaper-cli -- --evaluate --eval-data data/eval/repo_reaper.json --eval-format pretty --top-n 10 --fresh "$@"
