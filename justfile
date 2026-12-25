# list available recipes
default:
    @just --list

# run every check in the CI workflow, where each dependency is a required job
[group("ci")]
ci: fmt-check lint test-all deny

# run everything in the CI Test job. Add new checks here
[group("ci")]
test-all: test bench-check replay

# alias for the full local quality gate
[group("ci")]
check: ci

# format with nightly (required for rustfmt.toml options)
[group("dev")]
fmt:
    cargo +nightly fmt --all

# check formatting
[group("ci")]
fmt-check:
    cargo +nightly fmt --all -- --check

# run clippy with all workspace lints as errors
[group("ci")]
lint:
    cargo clippy --workspace --all-targets --all-features -- -D warnings

# run all workspace tests with warnings as errors, accepts extra args: just test -- --nocapture
[group("ci")]
test *ARGS:
    CARGO_BUILD_WARNINGS=deny cargo test --workspace {{ARGS}}

# run one crate's tests: just test-crate ranking
[group("dev")]
test-crate crate *ARGS:
    cargo test -p repo-reaper-{{crate}} {{ARGS}}

# run all cargo-deny checks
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

# replay seeded search and edit cases in a debug build
[group("ci")]
replay: bench-setup
    mkdir -p target
    cargo run --locked --quiet -p repo-reaper-core --example perf_fuzz -- --check-only --cases 32 --small 1024 --large 4096 --seed 1592642302 > target/generated.jsonl 2> target/generated.log || { cat target/generated.log >&2; exit 1; }
    .tools/benchmarks/bin/python -B -m benchmarks.generated.fuzz_report target/generated.jsonl --log target/generated.log

# run the scheduled advisory-only security audit
[group("ci")]
audit:
    cargo deny check advisories

# run the checked-in repo-native evaluation smoke set
[group("dev")]
eval-smoke *ARGS:
    cargo run -p repo-reaper-cli -- --evaluate --eval-data ./data/eval/repo_reaper.json --eval-format pretty --top-n 10 --fresh {{ARGS}}

# run the checked-in repo-native evaluation smoke set with field-aware ranking
[group("dev")]
eval-smoke-bm25f: (eval-smoke "--ranking-algorithm bm25f")

# run the checked-in repo-native evaluation smoke set with query likelihood ranking
[group("dev")]
eval-smoke-ql: (eval-smoke "--ranking-algorithm ql-dirichlet")

# compare the checked-in repo-native evaluation set against a saved JSON baseline
[group("dev")]
eval-compare baseline: (eval-smoke "--eval-compare" quote(trim_start_match(baseline, "baseline=")))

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
bench-profile: (_profile "search_bench")

# compare ranked IR search against regex candidate/search paths
[group("dev")]
bench-search-comparison *ARGS:
    cargo bench -p repo-reaper-core --bench search_bench -- search_comparison {{ARGS}}

# compare search paths under an external profiler
[group("dev")]
bench-search-comparison-profile *ARGS: (_profile "search_comparison" "search_comparison" ARGS)

_profile name *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p target/profiles
    if command -v samply >/dev/null 2>&1; then
        samply record --save-only -o target/profiles/{{name}}.json -- cargo bench -p repo-reaper-core --bench search_bench -- {{ARGS}}
    elif command -v cargo-flamegraph >/dev/null 2>&1; then
        cargo flamegraph -o target/profiles/{{name}}.svg --bench search_bench -p repo-reaper-core -- --bench {{ARGS}}
    else
        echo "install samply or cargo-flamegraph to capture benchmark profiles" >&2
        echo "  cargo install samply" >&2
        echo "  cargo install flamegraph" >&2
        exit 1
    fi

# run every proof and mutation check in the Verification workflow
[group("verify")]
verify-all: verify verify-mutants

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
verify-mutants: verify-verus-mutants verify-aeneas-mutants

# check that Verus rejects known planner, position, search and text bugs
[group("verify")]
verify-verus-mutants:
    verification/verus/mutants.sh

# check that Lean rejects known posting-list bugs
[group("verify")]
verify-aeneas-mutants:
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

# list the Cargo fuzz targets, which CI runs one job each
[group("verify")]
fuzz-targets:
    #!/usr/bin/env bash
    set -euo pipefail
    targets="$(cargo fuzz list)"
    for file in fuzz/fuzz_targets/*.rs; do
        name="$(basename "$file" .rs)"
        grep -qx "$name" <<<"$targets" || { echo "error: $file has no [[bin]] in fuzz/Cargo.toml" >&2; exit 1; }
    done
    echo "$targets"

# fuzz every target in turn and report all failures
[group("verify")]
fuzz-all seconds="60":
    #!/usr/bin/env bash
    set -euo pipefail
    targets="$({{quote(just_executable())}} fuzz-targets)"
    failed=""
    for target in $targets; do
        {{quote(just_executable())}} fuzz "$target" {{seconds}} || failed+=" $target"
    done
    if [[ -n "$failed" ]]; then echo "error: failed fuzz targets:$failed" >&2; exit 1; fi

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

# list the checks an aggregate recipe runs, which the Verification workflow reads
[group("verify")]
checks recipe="verify-all":
    #!/usr/bin/env bash
    set -euo pipefail
    # Recipes with no body only group others, so expand them.
    {{quote(just_executable())}} --dump --dump-format json | jq -r --arg recipe {{quote(recipe)}} '
        .recipes as $all
        | def checks:
            . as $name
            | ($all[$name] // error("no recipe named \($name)"))
            | if .body != [] then $name
              elif .dependencies == [] then error("\($name) runs nothing")
              else .dependencies[]
                | if .arguments == [] then .recipe | checks
                  else error("\($name) passes arguments to \(.recipe), so CI cannot run it alone") end
              end;
        [$recipe | checks] | unique[]'
