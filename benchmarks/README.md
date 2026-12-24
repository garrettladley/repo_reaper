# Measuring issue retrieval

This is a **localization** benchmark. The outcome is whether a search finds code
changed by the fix. It does not measure patch generation, test success, real
agent actions or real clicks.

## Reproduce

Build the binary and keep a copy per experiment. Python 3.9+, Git, curl, ripgrep
and DuckDB are used only by the benchmark. Run from the workspace root.

```sh
cargo build --locked --release -p repo-reaper-cli --bin rr
python3 -m pip install --target .tools/python --only-binary=:all: duckdb==1.4.3
export PYTHONPATH=.tools/python PYTHONDONTWRITEBYTECODE=1 RAYON_NUM_THREADS=3
python3 -m unittest discover -s benchmarks
python3 benchmarks/swebench.py fetch --split dev
python3 benchmarks/swebench.py prepare --split dev
python3 benchmarks/swebench.py run --split dev --output target/dev.jsonl
python3 benchmarks/report.py target/dev.jsonl -k 10
```

Add `--repo gin-gonic/gin` to each step for a small smoke run. The full
sample uses several GiB under `target/swe`. Only `fetch` requires network
access. It pins both datasets by revision and SHA-256, then fetches shallow
bare Git objects for the base commits. No target code, checkout hooks, builds
or tests are run. Use a fresh cache when changing the extraction rules.
For a paired comparison, repeat `run` with a new output name and pass
`--baseline target/dev.jsonl` to the report. Use `--binary PATH` for a frozen
binary and `--algo NAME` for a named ranker. A stopped run can use `--resume`.
Reserve `--split test` for evaluating a fixed design.

## Protocol

* [Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified)
  and [Multilingual](https://huggingface.co/datasets/SWE-bench/SWE-bench_Multilingual)
  supply issue text, a repository, its pre-fix commit and a reference patch.
  Select the first six tasks per repository by ascending SHA-256 of instance
  ID, or all when fewer exist. The SHA-256 of the repository name modulo three
  assigns remainder zero to development. There are 83 development tasks in
  19 repositories and 182 test tasks in 34 other repositories. These are
  custom splits of public test data, not official benchmark scores.
* Materialize regular UTF-8 blobs through 1 MiB, including tests, fixtures and
  docs. Exclude NUL-containing files, ignore-control files, links and submodules.
  Use the same tree for every method. Missing gold files count as misses.
* Derive three searches **only from the problem statement**. Use its first
  nonempty line (title), up to three case-sensitive literals chosen by identifier
  shape, code formatting, title presence and repetition, and the complete
  issue. The literal query simulates terms an agent could try with ripgrep.
  It is fixed before inspecting the patch. The Rust process receives empty
  relevance lists. No test patch, hints, new source or labels enter a query.
* The independent ripgrep baseline ORs those same literals as fixed strings.
  Sort by number of matches, breaking ties by path. That ordering is a benchmark
  heuristic. Uncapped recall and average candidate count quantify how much a
  later reranker can recover and how much it would have to read.
* The relevant set is distinct pre-existing text files from the fix, excluding
  new files and binary or rename-only diffs without an old-side patch header.
  Record old-side changed line ranges, anchoring insertion-only hunks to the
  preceding line or line one. A changed file can be incidental and useful
  unchanged files are unjudged. This is a proxy for developer relevance.
* Report task means separately by search type at a fixed cutoff. With H hits
  and G gold files, precision is H/k, recall H/G, and F1 is 2H/(k+G).
  AP divides the sum of precision at hit ranks by G. MRR uses the first hit.
  Empty results score zero. A paired report checks task and input identity,
  counts wins and losses and gives a 95% percentile interval for the recall
  difference from 2,000 seeded resamples of entire repositories.
* Each timing in a task row includes process startup, building one fresh index,
  three searches and JSON output. It excludes fixture preparation and ripgrep.
  Use separate repeated timing runs for latency and peak memory comparisons.
