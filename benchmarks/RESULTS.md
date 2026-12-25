# Search results against local main

The release build at `290a985` found at least one changed file in the first ten
results on **152 of 182 issues**, up from **100** on local `main` (`cbff210`).
The first result was relevant on **84 issues**, up from **32**. The excerpts
covered an edit location on **85 issues**. That leaves 67 cases where the
search found a relevant file but showed the wrong section, and 30 where
it missed every relevant file.

On one fixed issue per repository, fresh searches ran **24.31× faster**
with **96.1% lower peak RSS** by geometric mean. Each build used its own
defaults. The [timing results](#time-and-memory) include a separate
generated query with both builds set to the same named ranker.

## File retrieval on reserved projects

The balanced test panel contains 33 [SWE-bench Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified)
and 149 [SWE-bench Multilingual](https://huggingface.co/datasets/SWE-bench/SWE-bench_Multilingual)
issues from 34 repositories. The [custom split](issues/README.md#protocol) holds out
entire repositories and caps each project at six issues. Development used
19 different repositories, including Django. These scores measure local
issue-to-file retrieval. They do not measure whether an agent can fix a bug.

All 302 labeled pre-existing paths were present. Both executables searched
the same isolated pre-fix trees and received the same query texts. Only the
branch reports an indexed document count, which matched the expected count
on all 182 trees. An earlier baseline run predated the isolated traversal
policy and was discarded. The reported pair was run after freezing the
search implementation. No issue was dropped.

The table gives means across issues using the complete issue as query and
a cutoff of ten. The intervals cover paired differences from 2,000 seeded
bootstrap samples of whole repositories. Precision divides by ten even for a
short list. F1 is averaged per issue. Changes use the unrounded scores and
pp means percentage points. The reporter omits the interval for precision.

| Metric | main | Branch | Change | 95% interval for change |
|---|---:|---:|---:|---:|
| Recall | 47.19% | 72.64% | +25.45 pp | +16.36 to +35.06 pp |
| Precision | 6.65% | 10.27% | +3.63 pp | — |
| F1 | 11.22% | 17.27% | +6.05 pp | +3.83 to +8.39 pp |
| MRR | 0.275 | 0.596 | +0.322 | +0.242 to +0.408 |
| MAP | 0.236 | 0.518 | +0.281 | +0.208 to +0.357 |
| nDCG | 0.304 | 0.590 | +0.286 | +0.212 to +0.362 |

Full-issue recall improved on 69 issues, tied on 101 and declined on 12.
Giving each repository equal weight moved recall from 46.07% to 73.18%.
Of the 34 projects, 25 improved, five tied and four declined. Each decrease
below is based on six tasks. The timings come from the [one issue selected
per project](#fresh-processes-on-real-projects).

| Project | main recall | Branch recall | main ms | Branch ms |
|---|---:|---:|---:|---:|
| astral-sh/ruff | 66.67% | 50.00% | 6,073.13 | 230.96 |
| tokio-rs/axum | 42.50% | 33.61% | 356.33 | 16.85 |
| sharkdp/bat | 55.56% | 50.00% | 1,543.98 | 47.66 |
| redis/redis | 61.11% | 58.33% | 2,342.71 | 105.07 |

Both sources improved. Full-issue recall moved from 60.86% to 84.85% on
the 33 Verified tasks (seven projects) and from 44.16% to 69.94% on the 149
Multilingual tasks (27 projects). Pass `--dataset verified` or `--dataset multi`
to the reporting commands below to separate them.

Using only issue titles moved recall from 56.16% to 67.65%. Using the fixed
literal probes moved it from 46.73% to 60.34%. These are two more ways of
asking about the same issues.

### From a file to the relevant lines

With a budget of 210 lines across the top ten results, a selected excerpt
overlapped a changed line or insertion anchor on **85/182** issues (46.7%).
Taking the beginning of those same files reached 58/182 (31.9%). Across
1,427 edit blocks, mean per-issue block recall was 31.2% versus 16.9%.
Both methods use the branch's ranked paths. The older executable has no
equivalent excerpt report.

### A different kind of search

On [CoSQA development](public/README.md#cosqa) the default ranker trailed
`-r bm25-proximity` on the same build. Out of 500 questions the default
returned the labeled snippet in the top ten 240 times (48.0%, MRR@10
0.2834). BM25 proximity did so 258 times (51.6%, MRR@10 0.3137).
Both completed all 500 searches over the same 6,267 snippets in hash order.

A single [RepoQA integration check](public/README.md#repoqa) ranked the correct
file first but missed all target lines. Neither suite has a test score here.

## Time and memory

One process per task handled the title, literal probes and full issue in a
single `--evaluate` invocation. With launch order alternating, the sum
across the 182 tasks was 590.16 s on main and 34.32 s on the branch (17.2×).
Median task time was 2,069 versus 116 ms. These timings include startup and
evaluation and exclude tree preparation and the separate ripgrep baseline.
The branch also returned passage coordinates. Each task was measured once
per build on a shared machine. For timings of individual searches, use the
repeated CLI measurements below.

### Fresh processes on real projects

The [timing panel](timing/README.md#real-projects)
selects one issue per project by the size of its pre-fix tree, before looking
at scores or timings. Each build ran the full issue once to warm up and
then seven times in alternating order. Each run started a new process with
`RAYON_NUM_THREADS=2` and no saved index. Outputs differed by design.

The branch was **24.31× faster** by geometric mean. It reached 10× on
34 of 34 projects. The table gives geometric means of the 34 project medians.
The last column counts projects with a lower branch median.

| Measure | main | Branch | Reduction | Lower |
|---|---:|---:|---:|---:|
| Wall time (ms) | 1,736.25 | 71.42 | 95.9% | 34/34 |
| CPU time (ms) | 1,733.17 | 123.38 | 92.9% | 34/34 |
| Peak RSS (MiB) | 419.04 | 16.44 | 96.1% | 34/34 |

Speedup ranged from 14.01× on babel/babel to 46.04× on sympy/sympy.
This samples one question per repository. It does not predict latency for
all queries or long-running sessions.

### Fresh processes on generated source

Each run starts a process for `order status job` with `RAYON_NUM_THREADS=2`,
a warm filesystem cache, no saved index and stdout redirected to the null
device. After one discarded warm-up per build, seven pairs alternated launch
order. Wall time and peak resident memory are separate medians. The speedup
is the ratio of the unrounded medians. Both binaries counted every file on
all five scales and the branch was faster in all 35 default pairs.

| Files | main ms | Branch ms | Speedup | main MiB | Branch MiB |
|---:|---:|---:|---:|---:|---:|
| 16 | 16.78 | 5.19 | 3.23× | 21.11 | 9.94 |
| 128 | 43.67 | 7.23 | 6.04× | 32.30 | 10.16 |
| 1,024 | 284.54 | 19.79 | 14.38× | 108.30 | 10.95 |
| 4,096 | 1,144.80 | 59.46 | 19.25× | 356.53 | 12.48 |
| 16,384 | 4,596.85 | 245.50 | 18.72× | 1,352.75 | 18.58 |

Main prints file scores with `bm25-proximity`. The branch defaults to `code`
and prints excerpts. Explicitly setting `-r bm25-proximity` on both builds at
16,384 files gave **4,618.65 → 461.30 ms** (10.01×) and **1,352.69 → 23.89 MiB**.
This controls the ranker selection. The implementations and output formats
still differ. The largest fixture contains 12,685,599 source bytes. This
single common query cannot establish the speed of all search modes.

For default searches the [one-shot index](../README.md#working-set-for-a-single-query)
keeps postings for query terms and phrase components while counting all
tokens. The [ranker](../README.md#ranking) keeps a small heap and skips
metadata reads when a score bound rules out a candidate. The comparison
measures their combined effect with the other changes on the branch.

## Local verification

* Nightly formatting and Clippy over all targets and features passed with
  warnings denied. The workspace passed 568 tests with default features,
  561 without defaults and 570 with all features. These runs overlap. The
  86 Python adapter tests passed, including with site packages disabled.
* Verus checked 109 planner and 234 search items. Lean checked the regenerated
  posting kernels and the accompanying models, with no unexpected axioms in
  1,167 declarations. The verification scripts rejected 129 Verus and four
  Lean mutations. These proofs cover specified kernels and model properties.
  They do not certify the entire CLI or retrieval quality.
* The [seeded checks](generated/README.md#seeded-search-and-replay) covered 608 retrieval pairs and 288 scripted
  issue pairs across 32 language profiles. All 48 saved pairs reproduced every
  non-timing field. These are generated workloads without a model in the loop.
* All 17 [fuzz targets](../.github/workflows/verification.yml) finished with
  no failures in 25,947,338 executions. Each ran for 120 seconds with seed
  `1592642302`. The run count depends on the host and initial corpus.
* Fresh and cached searches agreed after a same-size, same-timestamp edit,
  a rename and a deletion. Batch searches agreed with independent commands.
  Stale frozen excerpts and stale piped candidates failed without partial output.

These checks ran locally on macOS on 2026-12-24. Hosted Linux CI has
not run for this local branch.
`cargo deny --offline check` passed using cached advisory data. It warned
about duplicate versions of four dependencies and one unused license entry.

## Reproduce the comparison

Use the [benchmark setup](README.md#quick-start). The commands use a fresh output
directory and build each side from its own archive and lockfile, `cbff210` for
main and `290a985` for the branch.
We measured release builds on an Apple M3 Max with 36 GB of RAM using
macOS arm64, Rust 1.99.1, Python 3.9.6 and DuckDB 1.4.3.

```sh
set -eu
export RAYON_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
mkdir -p target
out=$(mktemp -d "$PWD/target/comparison.XXXXXX")
build() {
  mkdir "$out/$1"
  git archive "$2" Cargo.toml Cargo.lock crates | tar -x -C "$out/$1"
  cargo build --release --locked --manifest-path "$out/$1/Cargo.toml" \
    --target-dir "$out/$1/target" -p repo-reaper-cli --bin "$3"
}
build base cbff2101c6166a2d832e61a4b3eb7c72cc211471 repo-reaper-cli
build branch 290a985a287e70ed744c9052062ac1970909bbd3 rr
base="$out/base/target/release/repo-reaper-cli"
rr="$out/branch/target/release/rr"

for scale in micro small medium large xl; do
  just corpus "$out/$scale" "$scale" 1592642302
  python3 -m benchmarks.timing.command --runs 7 --baseline "$base" "$rr" \
    -d "$out/$scale/tree" 'order status job' > "$out/$scale.jsonl"
done
python3 -m benchmarks.timing.command --runs 7 --baseline "$base" "$rr" \
  -r bm25-proximity -d "$out/xl/tree" 'order status job' > "$out/same-xl.jsonl"

python3 -m benchmarks.issues fetch --split test --sample balanced
python3 -m benchmarks.issues prepare --split test --sample balanced
python3 -m benchmarks.issues run --split test --sample balanced \
  --binary "$rr" --context-lines 210 --output "$out/branch.jsonl" \
  --reference "$base" "$out/main.jsonl"
python3 -m benchmarks.issues.report "$out/main.jsonl" -k 10
python3 -m benchmarks.issues.report "$out/branch.jsonl" --baseline "$out/main.jsonl" -k 10
python3 -m benchmarks.timing.repos "$out/branch.jsonl" --query issue --runs 7 \
  --baseline "$base" --binary "$rr" --allow-output-change > "$out/repos.json"
```

The datasets and their source revisions are pinned in [the dataset module](issues/datasets.py).
Only the fetch step needs network access once the dependencies are installed.
Keep future tuning on development issues. Use a fresh, disjoint sample to
assess changes suggested by these results.
