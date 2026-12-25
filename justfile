# list available recipes
default:
    @just --list

# run the same quality gates as the pull request CI workflow
[group("ci")]
ci: fmt-check lint test bench-check deny

# alias for the full local quality gate
[group("ci")]
check: ci

# format with nightly (required for rustfmt.toml options)
[group("dev")]
fmt:
    cargo +nightly fmt --all

# check formatting the same way CI does
[group("ci")]
fmt-check:
    cargo +nightly fmt --all -- --check

# run clippy with all workspace lints as errors
[group("ci")]
lint:
    cargo clippy --workspace --all-targets --all-features -- -D warnings

# run all workspace tests, accepts extra args: just test -- --nocapture
[group("ci")]
test *ARGS:
    cargo test --workspace {{ARGS}}

# run one crate's tests: just test-crate ranking
[group("dev")]
test-crate crate *ARGS:
    cargo test -p repo-reaper-{{crate}} {{ARGS}}

# run cargo-deny checks the same way CI does
[group("ci")]
deny:
    cargo deny check

# install the pinned benchmark tools in an ignored environment
[group("dev")]
bench-setup:
    test -x .tools/benchmarks/bin/python || python3 -m venv .tools/benchmarks
    .tools/benchmarks/bin/python -m pip install --quiet --disable-pip-version-check --only-binary=:all: -r benchmarks/requirements.txt

# test and type check the benchmark harness
[group("ci")]
bench-check: bench-setup
    .tools/benchmarks/bin/python -B -m unittest discover -s benchmarks -t .
    .tools/benchmarks/bin/python -B -m mypy --config-file benchmarks/mypy.ini

# run the scheduled advisory-only security audit
[group("ci")]
audit:
    cargo deny check advisories

# run the checked-in repo-native evaluation smoke set
[group("dev")]
eval-smoke:
    cargo run -p repo-reaper-cli -- --evaluate --eval-data ./data/eval/repo_reaper.json --eval-format pretty --top-n 10 --fresh

# run the checked-in repo-native evaluation smoke set with field-aware ranking
[group("dev")]
eval-smoke-bm25f:
    cargo run -p repo-reaper-cli -- --evaluate --eval-data ./data/eval/repo_reaper.json --eval-format pretty --top-n 10 --fresh --ranking-algorithm bm25f

# run the checked-in repo-native evaluation smoke set with query likelihood ranking
[group("dev")]
eval-smoke-ql:
    cargo run -p repo-reaper-cli -- --evaluate --eval-data ./data/eval/repo_reaper.json --eval-format pretty --top-n 10 --fresh --ranking-algorithm ql-dirichlet

# compare the checked-in repo-native evaluation set against a saved JSON baseline
[group("dev")]
eval-compare baseline:
    baseline="{{baseline}}"; cargo run -p repo-reaper-cli -- --evaluate --eval-data ./data/eval/repo_reaper.json --eval-format pretty --top-n 10 --fresh --eval-compare "${baseline#baseline=}"

# compile the workspace
[group("dev")]
build:
    cargo build --workspace

# run the core Criterion benchmark harness
[group("dev")]
bench:
    cargo bench -p repo-reaper-core --bench search_bench

# run the core Criterion benchmark harness under an external profiler
[group("dev")]
bench-profile:
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p target/profiles
    if command -v samply >/dev/null 2>&1; then
        samply record --save-only -o target/profiles/search_bench.json -- cargo bench -p repo-reaper-core --bench search_bench
    elif command -v cargo-flamegraph >/dev/null 2>&1; then
        cargo flamegraph -o target/profiles/search_bench.svg --bench search_bench -p repo-reaper-core -- --bench
    else
        echo "install samply or cargo-flamegraph to capture benchmark profiles" >&2
        echo "  cargo install samply" >&2
        echo "  cargo install flamegraph" >&2
        exit 1
    fi

# compare ranked IR search against regex candidate/search paths
[group("dev")]
bench-search-comparison *ARGS:
    cargo bench -p repo-reaper-core --bench search_bench -- search_comparison {{ARGS}}

# compare search paths under an external profiler
[group("dev")]
bench-search-comparison-profile *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p target/profiles
    if command -v samply >/dev/null 2>&1; then
        samply record --save-only -o target/profiles/search_comparison.json -- cargo bench -p repo-reaper-core --bench search_bench -- search_comparison {{ARGS}}
    elif command -v cargo-flamegraph >/dev/null 2>&1; then
        cargo flamegraph -o target/profiles/search_comparison.svg --bench search_bench -p repo-reaper-core -- search_comparison {{ARGS}}
    else
        echo "install samply or cargo-flamegraph to capture benchmark profiles" >&2
        echo "  cargo install samply" >&2
        echo "  cargo install flamegraph" >&2
        exit 1
    fi

# prove the planner and posting-list kernels correct
[group("verify")]
verify: verify-verus verify-aeneas

# prove the trigram planner sound with Verus
[group("verify")]
verify-verus:
    verification/verus/run.sh

# prove the posting-list merges correct with Aeneas and Lean
[group("verify")]
verify-aeneas:
    verification/aeneas/run.sh

# check that the proofs reject known planner and merge bugs
[group("verify")]
verify-mutants:
    verification/verus/mutants.sh
    verification/aeneas/mutants.sh

# Fuzz a kernel with nightly and cargo-fuzz
[group("verify")]
fuzz target="plan_soundness" seconds="60" seed="0":
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p fuzz/corpus/{{target}} fuzz/seeds/{{target}}
    args=(-max_total_time={{seconds}})
    if [[ "{{seed}}" != 0 ]]; then args+=(-seed={{seed}}); fi
    case "{{target}}" in
        generated_search|generated_edits) args+=(-max_len=17) ;;
        batch_filters) args+=(-max_len=12) ;;
    esac
    if [[ "{{target}}" == plan_* ]]; then args+=(-dict=fuzz/regex.dict); fi
    cargo +nightly fuzz run {{target}} fuzz/corpus/{{target}} fuzz/seeds/{{target}} -- "${args[@]}"

# Emit JSONL for seeded retrieval checks or replay a saved pair
[group("verify")]
perf-fuzz *ARGS:
    cargo run --locked --quiet --release -p repo-reaper-core --example perf_fuzz -- {{ARGS}}

# Benchmark fielded and flat indexing, ranked lookup, and regex at selected scales
[group("dev")]
bench-scale scales="micro,small" *ARGS:
    RR_SCALE="{{scales}}" cargo bench -p repo-reaper-core --bench scale -- {{ARGS}}

# Generate a fresh standalone source tree and evaluation JSON
[group("dev")]
corpus dir scale="medium" seed="1592642302":
    cargo run --release -p repo-reaper-workload -- "{{dir}}" "{{scale}}" "{{seed}}"

# Sample a local source manifest and label new query and file pairs
[group("dev")]
mix dir scale sources seed="1592642302":
    cargo run --locked --release -p repo-reaper-workload -- "{{dir}}" "{{scale}}" "{{seed}}" --sources "{{sources}}"
