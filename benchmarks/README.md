# Measuring issue retrieval

This is a **localization** benchmark. The outcome is whether a search finds code
changed by the fix. The benchmark measures file and excerpt retrieval. It does
not grade patches or tests, or use observed clicks.

The [comparison on 182 held-out issues](RESULTS.md) covers file rankings,
excerpt coverage, project-level regressions, timings and peak memory.

The [comparison with main](optimizations.html), the [first follow-up](optimizations-since.html)
and the [mixed and seeded workloads](optimizations-swarm.html) are
self-contained interactive snapshots. Compare timings within a snapshot
because host load and filesystem caches change between runs.

For a local check without downloads, see [seeded search and replay](SEEDED.md).
It includes generated issue localization, planted literal queries and scripts
for comparing the exact same inputs across two builds.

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

## Check sensitivity to issue formatting

Add `--formats` to a direct `run` with fixed probes. This reuses each
revision and its labels for all eight ranked searches in one batch.

```sh
python3 benchmarks/swebench.py run --split dev --formats --output target/formats-dev.jsonl
python3 benchmarks/report.py target/formats-dev.jsonl -k 10
```

Compare each format with `issue` within its repository. The five extra
queries put a request, a Markdown heading, an XML tag or an email subject
label around the issue, or collapse all whitespace to single spaces.
The last transformation can erase meaningful whitespace in code. These
are dependent observations of **one** issue. A single-line issue can even
be unchanged by collapsing whitespace. Keep the scores separate and
compare executables with `--formats` enabled on both. Agent sessions
and probe-only runs have their own query protocol.

## Additional task sources

Keep the default 800 issues unchanged. Two optional panels use the same
repository split, isolation, cutoff, literal probes and executable. Their
project names are disjoint from each other and from the original suite.
All target repositories are read as data. Never run their setup, build,
solution or verifier scripts. Keep generated data in the ignored cache
and respect the licenses of the sources.

```sh
for suite in fixes qa; do
  python3 benchmarks/swebench.py fetch --suite "$suite" --split dev
  python3 benchmarks/swebench.py prepare --suite "$suite" --split dev
  python3 benchmarks/swebench.py run --suite "$suite" --split dev \
    --output "target/$suite-dev.jsonl"
  python3 benchmarks/swebench.py agent --suite "$suite" --split dev \
    --probes suggested --context-lines 210 --output "target/$suite-agent-dev.jsonl"
  python3 benchmarks/report.py "target/$suite-dev.jsonl"
done
```

* `--suite fixes` uses [Kotlin 2.0](https://github.com/Kotlin/kotlin-swe-bench),
  [SWE-bench Pro](https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro)
  and [MultiLang](https://huggingface.co/datasets/SWE-bench-Live/MultiLang).
  Consider tasks with at least one existing file in the solution diff.
  Assign projects to the first eligible source, reserving the original and
  Q&A projects. Order each language's remaining MultiLang projects by the
  SHA-256 of the lowercase project name and take six. Order issues within
  a project by the hash of their source-qualified ID and take up to two.
  This selects 52 development tasks on 34 projects and 81 test tasks on
  50 projects. `remaining` and `all` stay within these projects. A public
  fork supplies the exact base object of the archived crawler task.
* `--suite qa` uses the 124 prompts and pinned revisions of
  [SWE-Atlas-QnA-AA](https://huggingface.co/datasets/ArtificialAnalysis/SWE-Atlas-QnA-AA).
  Count relative paths mentioned in a reference answer only when they
  include a directory and a file extension, exist at the revision, and
  the basename is absent from the question, ignoring case. Report the
  fraction of questions with any such evidence before ranking. These
  sparse labels measure recovery of cited files. They cannot establish
  answer quality or excerpt accuracy. Keep them separate from fix scores.

The ranker receives the problem statement or question and the source tree.
Probe selection sees only the prompt. No patch, hidden requirements,
reference answer, solution paths or rubric go to either component. Direct
Q&A runs omit excerpt flags. Use `--language cs` or `--dataset kotlin` on
the report for subgroup checks. The source revisions and checksums live
in `task_sources.py` and `task_sources.sha256`. The original Parquet files
are used to reserve their repository names. Once fetched, subsequent
prepare and run commands work offline.

## Public query adapters

Keep the source corpus separate from questions, labels, predictions, caches
and receipts. Both adapters work on local data. Run the examples below from
the workspace root after building the release binary. The inputs live in
`target/public` and the two output directories should initially be absent.

### CoSQA

Use the code map and development split from the
[pinned retrieval data](https://github.com/Jun-jie-Huang/CoCLR/tree/14ebcacf9e9bc3e7109102632bc63047876f27d2/data/search).
The 500 questions share a pool of 6,267 snippets. The default layout assigns
filenames in SHA-256 order, independently of the labels. Different filenames
can change path matches and tie breaks. Keep the receipt for each run.

```sh
python3 -B benchmarks/cosqa.py prepare target/public/code_idx_map.txt \
  target/public/cosqa-retrieval-dev-500.json target/cosqa --split dev
python3 -B - <<'PY' > target/snippets.jsonl
from pathlib import Path
import json, subprocess

root = Path('target/cosqa')
questions = list(map(json.loads, (root / 'queries.jsonl').read_bytes().splitlines()))
payload = ''.join(json.dumps(q['query']) + '\n' for q in questions).encode()
cmd = ['target/release/rr', '--batch', '--files', '-n', '100', '-d', root / 'corpus']
rows = subprocess.check_output(cmd, input=payload).splitlines()
assert len(rows) == len(questions)
for q, row in zip(questions, rows):
    print(json.dumps(dict(id=q['id'], paths=[hit['path'] for hit in json.loads(row)])))
PY
python3 -B benchmarks/cosqa.py score target/cosqa target/snippets.jsonl
```

Count distinct file paths in first-seen order. Supply one response per
question, including an explicit `error` or `timeout` row for a failed query.
The example stops if the batch itself fails. The scorer refuses missing or
duplicate IDs and checks the prepared snippets before scoring.

### RepoQA

Use the compressed [June 23, 2024 release](https://github.com/evalplus/repoqa_release/releases/tag/2024-06-23).
Scoring needs `tiktoken` (tested with 0.11.0) and a locally cached
`o200k_base` vocabulary. This example checks one development question.

```sh
printf '%s\n' '["python-psf__black-00"]' >target/selection.json
python3 -B benchmarks/repoqa.py prepare target/public/repoqa.json.gz target/repoqa \
  --ids target/selection.json >target/questions.jsonl
python3 -B - <<'PY' >target/passages.jsonl
import json, subprocess

with open('target/questions.jsonl') as questions:
    for line in questions:
        q = json.loads(line)
        cmd = ['target/release/rr', '--json', '-n', '50', '-d', q['root'], '--', q['query']]
        p = subprocess.run(cmd, stdout=subprocess.PIPE)
        out = dict(id=q['id'], status='error')
        if p.returncode in (0, 1):
            out.update(status='complete', results=json.loads(p.stdout))
        print(json.dumps(out))
PY
python3 -B benchmarks/repoqa.py score target/repoqa target/passages.jsonl \
  --ids target/selection.json >target/coverage.jsonl
```

Each question points to its own repository. Preparation writes all snapshots
but emits only selected requests. Scoring checks the first 50 passages
against the original source, ranks distinct paths and charges each distinct
file and line coordinate once. A line exceeding the remaining budget ends
that prefix. The score includes all target lines, including blank lines.
Missing and failed queries count as misses. File rank and full coverage at
8,000 tokens are separate measures. The [Lean model](../verification/aeneas/PostingsKernel/Discovery.lean)
checks the prefix cutoff for given line costs. Tokenization, file checks
and coordinate conversion are covered by executable tests.

## Check the sampling effect

The default `--sample balanced` chooses up to six tasks per repository.
`--sample remaining` selects the disjoint complement, using the same order,
split and labels. `--sample all` covers all 800 issues from 799 revisions.
The development split contains 83 balanced and 332 additional issues.
The test split contains 182 balanced and 203 additional issues. No repository
crosses splits. Treat the additional issues from development repositories
as a within-repository check, even if their texts were never used for tuning.
Use `repo_mean` for comparisons across projects and report task means alongside
it. One development repository alone supplies 231 issues in the full set.
The outer fields give each task equal weight and count task wins and losses.
Inside `repo_mean` the unit is one repository, including paired changes,
bootstrap confidence intervals and recall wins and losses.

### Compare fresh searches across repositories

Use a direct run on prepared trees. The timing panel selects the upper median
tree by bytes per repository, breaking ties by task ID. Selection ignores both
rankings and elapsed time. The default query uses the full issue. Also run
`--query literals` to exercise the short synthetic searches.

```sh
RAYON_NUM_THREADS=1 python3 benchmarks/measure_repos.py target/dev.jsonl \
  --baseline target/before/rr --binary target/release/rr --runs 7 > target/timings.json
```

Each program gets a discarded warm-up. Alternate launch order within a
repository and reverse the initial order on successive repositories. Time
each fresh process through exit, with warm filesystem caches and no saved
index. Check byte-identical output on the warm-up. For a deliberate change
to ranking or display, pass `--allow-output-change` and compare retrieval
separately. The report keeps every sample, the hashes of both programs and
outputs, and the geometric mean of candidate over baseline median ratios.
Values below one indicate a reduction. Look at the worst ratio and individual
project results alongside the mean for wall time, CPU time and peak RSS.

For example, after preparing the balanced sample, use a saved reference
binary to compare the file rankings on the rest of the development set.

```sh
python3 benchmarks/swebench.py fetch --split dev --sample remaining
python3 benchmarks/swebench.py run --split dev --sample remaining --transient \
  --binary target/release/rr --context-lines 210 --output target/rest-dev.jsonl \
  --reference target/before/rr target/before-rest-dev.jsonl --resume
python3 benchmarks/report.py target/rest-dev.jsonl --baseline target/before-rest-dev.jsonl
```

`--transient` keeps already prepared trees and materializes missing trees
one at a time under the cache, releasing each after use. `--reference`
uses the reference binary's default file ranker without excerpt collection.
Both processes receive the same pre-fix tree and queries, alternating order
per issue. Each output can resume independently. Avoid comparing the task
times when only one binary produces excerpts. To report on an entire
split, concatenate the two disjoint runs made with identical binaries
and settings per side, then run the report on the two combined files.
Keep the balanced results visible. Recorded searches cover the Verified
portion of both samples.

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
  Disable ignore rules explicitly. For older evaluation binaries that always
  use Git rules, an empty `.git` directory beside the generated tree stops
  parent discovery and supplies an empty home for global excludes. It contains
  no Git data. This keeps a surrounding checkout's rules from hiding nested
  directories such as `tests/target`. Use fresh outputs after changing this
  policy. Runs with different policies cannot be combined.
* Evaluation JSON includes `corpus.indexed_documents`, `skipped_documents`
  and `respect_gitignore`. Reject a nonzero skip count, enabled ignores or
  any difference from the materialized document count. Reports record the
  number of issues checked as `checked_file_counts`. Older references omit
  these counters. A count check assumes all indexed paths are unique and
  confined to the intended tree. Keep inputs immutable during the run.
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
  Binary nDCG divides the sum of 1/log2(rank+1) at hit ranks by its value
  for an ideal ordering. A file receives credit once. Empty results score
  zero. The additional `repo_mean` weights every repository equally after
  averaging its tasks. A paired report checks task and input identity,
  counts recall wins and losses and gives 95% percentile intervals for the
  recall, F1, MRR, MAP and nDCG differences from 2,000 seeded resamples of
  entire repositories. These intervals describe this sample and do not
  account for repeated tuning on the development set.
* Each timing in a task row includes process startup, building one fresh index,
  three searches and JSON output. It excludes fixture preparation and ripgrep.
  Use separate repeated timing runs for latency and peak memory comparisons.

## Generate exact-search tasks on mixed source

The original template workload is small and repeats up to 64 distinct
queries across sizes. Keep it for timing comparisons. For a larger workload,
sample actual source from the three development panels and generate new
queries. Put the direct run files below in their corresponding cache
directories alongside the prepared trees. Use the default balanced samples.

```sh
python3 benchmarks/mix.py target/swe/dev.jsonl target/swe/fixes-dev.jsonl \
  target/swe/qa-dev.jsonl > target/sources.json
just mix target/mixture huge target/sources.json 1592642302
RAYON_NUM_THREADS=1 target/release/rr --evaluate --eval-format json \
  --eval-data target/mixture/eval.json --respect-gitignore false \
  --top-n 10 > target/mixture-report.json
python3 benchmarks/report_mix.py target/mixture target/mixture-report.json
```

The manifest uses one median-sized revision per project and discards the
tasks, answers and rankings. Each record contains a two-component repository
name, a root of regular UTF-8 files, a base revision, file count and byte
count. Other prepared trees can use this same JSON format. The generator
rejects symlinks, special files and changes to the expected counts.

* The five standard sizes also work here. Larger options are
  `xxl` (65,536 files), `huge` (131,072) and `all`.
  Files are selected in seeded rounds across active projects. File sets
  nest across scales, query banks are labeled anew on each tree.
* Each file offers at most one identifier and one quoted fragment until
  the candidate pools fill. An independent overlapping byte search scans
  every line. Identifiers must be whole words, where a word consists
  of alphanumeric characters and underscores.
  Quoted fragments match literal text anywhere on a line. Both are
  case-sensitive. Every distinct matching file and line receives credit.
* Exclude entire queries with more than ten files or 64 matching lines.
  Interleave the two kinds, up to one query per file on average and 16,384
  total. This measures selective lookup. The issue and Q&A panels measure
  a different task and should be reported separately.
* `mix.json` records the seed, files per project, byte count, extensions,
  number of queries and BLAKE3 digest of the ordered paths and source bytes.
  The generated tree and `eval.json` contain upstream source. Keep them local.

Use `mix.py --split test` with the three balanced test runs after freezing
the design. The manifest builder checks the partition against a hash of
each project name. Mixing development and test projects fails.

`report_mix.py` recomputes query means at cutoffs 1, 5 and 10. Pass
`--baseline previous.json` for an earlier run on the same immutable fixture.
Both runs must match the indexed file count and all query shapes and labels.
The tree digest comes from the generator. A count check alone cannot detect
an in-place source edit. Regenerate the fixture to verify the digest.

Use `--seen earlier/eval.json` once per earlier query bank to report how
many strings appeared previously, ignoring case. A new string can still come
from a familiar project. For each project and extension the report counts
distinct query/file pairs found among the first k results and divides by
the total number of labeled pairs for that group. It gives each project
with at least one label equal weight in the separate file recall mean.
Extensions are filename suffixes. They do not identify a language reliably.

## Timings and memory

### Replay the same queries in memory

Use the evaluation JSON from either generator. The following run times
one complete top-ten pass over the mixed fixture per Criterion iteration.

```sh
RR_REPLAY="$PWD/target/mixture/eval.json" RAYON_NUM_THREADS=1 \
  cargo bench --locked -p repo-reaper-core --bench replay -- '/all/'
```

Use `/plain/` for queries without parsed phrases and `/phrase/` for
queries with them. Omitting the filter runs all three groups. The two
slices overlap the full pass. Each benchmark name includes the number
of indexed files and queries in the pass. Report elapsed time **per pass**
or queries per second. One iteration visits every query in input order.
Large fixtures need at least ten passes per group, plus warm-up.

The benchmark analyzes queries and builds the default code index once
using the union of query terms. It accepts a materialized `local_root`,
disables Git ignores and rejects skipped files. Each timed iteration
includes scoring, selection, result paths and dropping the results.
Traversal, indexing, query analysis, excerpt selection and writing JSON
are outside the timing. Use the CLI for peak RSS and end-to-end latency.
Keep both binaries on the same fixture and record its digest from
`mix.json` when available.

### Procedural scales

`just bench-scale` runs Criterion on micro and small by default. Set a
comma-separated scale list to opt into larger trees. The generator streams one
file at a time using a fixed 64-bit recurrence and sixteen source templates.
The five sizes are 16, 128, 1,024, 4,096 and 16,384 files. Set `RR_SEED` to
an unsigned decimal value to change the default 1592642302. Files are generated
before timing. Build benchmarks include filesystem reads, analysis and drop.
The `projection/SIZE/{absent,common,issue}` group instead starts from a
resident corpus. It includes cloning the owned inputs, serial lexical
analysis, building just the requested postings and dropping the index.
Rank benchmarks reuse the index and the analyzed query. A filtered run can
still build the fixture and index once.

```sh
export RAYON_NUM_THREADS=3
just bench-scale medium 'rank/medium/bm25-proximity/common' --noplot
just bench-scale medium 'cache/medium/(rebuild|full|projected|frozen)' --noplot
just bench-scale micro '^source/' --noplot
just corpus target/example medium 1592642302
target/release/rr --evaluate --eval-data target/example/eval.json
python3 benchmarks/measure.py --runs 7 target/release/rr -d target/example/tree 'order status job'
```

The generator's declaration labels check plumbing and scale. They are not
evidence of real-world relevance. For paired CLI measurements, add
`--baseline path/to/original-rr` before the candidate binary. The runner
discards a warm-up, alternates binary order, suppresses stdout, and reports
wall time and CPU milliseconds plus peak RSS per child in MiB via wait4 on
macOS or Linux. The file cache is warm. Unless a cache directory is provided
each process builds an index from scratch. Keep cache directories separate
when comparing binaries with different snapshot schemas.

The source group compares whole-file and chunked reads of small and large
text, split UTF-8 scalars and a binary with an early NUL. To measure the
process memory cost of discarding large binaries, use a scratch directory
with one text file and four sparse 64 MiB files. Check that both searches
return just the text file before comparing times.

```sh
export RAYON_NUM_THREADS=3
assets=$(mktemp -d target/assets.XXXXXXXX)
python3 - "$assets" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1])
(root / 'visible.txt').write_text('reschedule_service_process')
for i in range(4):
    with (root / f'archive{i}').open('wb') as out:
        out.write(b'B' * (4100 if i == 0 else 20))
        out.truncate(64 << 20)
PY
target/before/rr reschedule_service "$assets" --json
target/release/rr reschedule_service "$assets" --json
python3 benchmarks/measure.py --runs 11 --baseline target/before/rr target/release/rr reschedule_service "$assets" --json
```

The cache group measures lexical snapshot rebuilds including persistence,
complete reads and reads for the three terms in `order status job`.
The full and projected reads validate the current source files and assert snapshot reuse.
The frozen measurement projects the same terms on a fixed source tree, skipping validation.
The timed operations include teardown and exclude ranking.

To compare two cache formats end to end, give each binary its own temporary
directory. The harness requires a successful search. It compares the complete
JSON from each warm-up against the baseline's fresh answer and rejects snapshot
rewrites during warm lookups. It records the index size in bytes. With
`--frozen` it interleaves validating and frozen reads of the same snapshot.
Both modes must reproduce the fresh JSON. Report them separately.

```sh
python3 benchmarks/measure_cache.py --runs 9 --baseline target/before/rr target/release/rr target/example/tree 'order status job'
python3 benchmarks/measure_cache.py --runs 9 --frozen target/release/rr target/example/tree 'order status job'
```

For the first cached search after editing files, use a private generated
tree. The harness sets the edited files back to their previous timestamps
and changes the bytes without changing the length. Before timing, both
binaries must match a fresh reference query as a term appears and
disappears. Each timed iteration uses fresh bytes, with separate cache
directories for each binary. Generation and edits are outside the timer.

```sh
cargo build --locked --release -p repo-reaper-workload
python3 benchmarks/measure_edits.py --scale xl --baseline target/before-rr --runs 7
python3 benchmarks/measure_edits.py --scale large --edits 64 --runs 7
```

To measure repeated lookups on a fixed checkout, use a generated evaluation.

```sh
python3 benchmarks/repeat.py target/release/rr target/example/eval.json --count 16 --runs 7
python3 benchmarks/repeat.py target/release/rr target/example/eval.json --regex --count 16 --runs 7
```

The runner checks each batch against the concatenated one-shot JSON during
warm-up. Each timing includes startup and the first index build. It sums
wall and CPU time across individual searches and takes their maximum peak
RSS. Use `--baseline PATH` to time two batch implementations after checking
both against the candidate's independent searches. The regex workload
cycles through literal identifiers, word boundaries, alternatives and
variable-length classes. It uses up to 16 identifier queries from the
generated set. Use `--count 4` for a micro tree.

For response latency, keep the process running and submit one request at a
time. Each measurement includes sending the request and reading the complete
response, including JSON. The initial request also includes process launch.
The harness compares every response digest against a one-shot search and
reports separate medians for first and subsequent requests. The subsequent
p95 pools all requests after the first from all measured runs. This is
sensitive to the composition and order of the workload.

```sh
python3 benchmarks/latency.py --regex --evaluation target/example/eval.json
python3 benchmarks/latency.py --regex --directory crates 'fn analyze' 'impl Config' 'fn new\('
```

Drop `--regex` for ranked queries. Pass `--baseline PATH` to compare compatible
binaries. A ranked `--index-dir` measures a prewarmed cache. Keep it outside
the corpus and measure distinct binaries separately.

Criterion's `regex/SIZE/first` includes filter construction. The
`regex-warm/SIZE/{literal,variable,missing,short}` cases reuse a prepared
session, compile each expression and visit matches without printing them.
The variable pattern targets a declaration on the default seed. Use the
same seed for both binaries.

Replay an ordered mixed bank through one fresh regex process per sample.
This escapes the identifier and navigational fragments as literal regexes.
Every warm-up must return a JSON array per input with identical output
digests. Timed runs drain the pipe and include first response, startup,
last output and process exit. Use `--patterns bank.jsonl` in place of
`--count` for a file with one JSON-encoded regex string per line.

```sh
RAYON_NUM_THREADS=1 python3 benchmarks/measure_regex_batch.py \
  target/mixture/eval.json --baseline target/before-rr --count 12288 --runs 5
```

For regex memory pressure, run the following from the workspace root.

```sh
python3 benchmarks/measure_regex.py --baseline target/before-rr --runs 7
python3 benchmarks/measure_regex.py --oversized --baseline target/before-rr --runs 9
```

One tree has 48 files and 1,179,648 single-character matches. The other
has 32 files just over 1 MiB each and one match per file. The warm-up
counts output rows and compares streaming digests over the same path names.
Timed runs include formatting and writing to the null device. These tests
exercise ordered output independently of the indexed candidate planner.
The oversized workload places one hit across the 64 MiB boundary in each of
two files. The first character is a split UTF-8 scalar. The two patterns
cover an exact literal and a variable-length expression on the same bytes.

To include pipe startup and observe the first output byte, add
`--first-byte` to `measure.py`. It drains the rest of stdout and reports
`first_ms` alongside the full runtime. Use a pattern with hits and compare
the same output order and tree. The position of the first matching file
matters. For example, after generating the default XL fixture, run

```sh
python3 benchmarks/measure.py --first-byte --runs 7 target/release/rr \
  -d target/example-xl/tree regex resolve_audit_document_0
```

For a series of searches on one stable fixture, compare the same binary
invoked separately per query and as a streaming worker. This check first
compares the exact output bytes. It then alternates measurement order and
reports total wall and CPU time and the largest child RSS per series. Use
an external cache directory to include warm snapshot validation.

```sh
python3 benchmarks/repeat.py target/release/rr target/example/eval.json --count 16
python3 benchmarks/repeat.py target/release/rr target/example/eval.json --count 16 --index-dir target/example-cache
```

## Profile-guided builds

Install the matching `llvm-tools-preview` rustup component, or pass the path
to that toolchain's `llvm-profdata` with `--profdata`. Run from the workspace
root with no custom Rust compiler flags. Pick a fresh output directory.

```sh
export CARGO_BUILD_JOBS=2 RAYON_NUM_THREADS=3
python3 benchmarks/build_pgo.py target/guided
just corpus target/pgo-eval xl 1592642302
python3 benchmarks/measure.py --runs 9 --baseline target/guided/rr-release \
    target/guided/rr-pgo --json -d target/pgo-eval/tree 'order status job'
python3 benchmarks/latency.py --runs 9 --baseline target/guided/rr-release \
    --binary target/guided/rr-pgo --regex --evaluation target/pgo-eval/eval.json
```

The paired release, instrumented and optimized binaries use the same
explicit host target, locked dependencies and feature set. Use `--minimal`
for parser-free builds on all three passes. Training uses a medium tree
with seed `0xCAFEF00D` and exercises thirteen workloads, including cached
and fresh rankings, streamed requests, regex and ripgrep input. Neither
the issue benchmark nor its labels enter the profile. The check uses a
small tree with seed `0x5EEDCAFE`. It compares the reference and optimized
output bytes by SHA-256 and checks single responses against batch prefixes.
Inspect `report.json` for compiler versions, flags, binary sizes, profile
counts and digests. Build times can include reused dependencies.

Keep the uninstrumented binary as the reference. Workloads with different
branches can regress with a profile. Re-measure on separate inputs before
adopting a profile. The locked `cc` build dependency keeps Rust profiling
flags off native C and C++ compilers with potentially incompatible profile
formats. Discard profiles from failed runs.

## Localizing a change within a file

Measure the cost of reading and selecting a source range on a frozen
snapshot with the following command. Both binaries need `--frozen-index`.

```sh
python3 benchmarks/measure_passages.py --binary target/release/rr --baseline target/before-rr --runs 9
```

Each binary builds a private snapshot. The runner checks the exact output
against the build and the other binary before interleaving fresh processes.
The inputs include eight million blank lines followed by a match, a direct
line reference, repeated identifiers with CRLF and a single long line.
`dense` allows early termination on the first line. `partial` adds a
filename-only term, and `late` adds a term on the last line. Both force a
full scan. Criterion's `passage/SIZE` group isolates selection in memory.

Add `--lines 21` to the Python runner to collect source coordinates and
measure localization. The CLI's `--evaluate --eval-format json --eval-passages`
exports one predicted range per returned path, in query and rank order.
It omits the source text. The runner checks byte and line offsets against
the pre-fix files. Report timings separately from a plain file-only run.

The comparisons hold the ranked paths fixed. Each method has the same
line and 4096-byte limits per file. `head` starts at the first line. `first`
centers the first case-sensitive occurrence of any of the three issue-derived
literals and falls back to the header. Actual bytes vary by line length.
`hit` measures whether any returned span intersects a change, `file_recall`
counts gold files with a localized change, and `edit_recall` is the fraction
of changed blocks covered, averaged per issue. A block consists of consecutive
deletions or replacements. Pure insertions use the preceding line or line 1
at the start of a file. Context lines between changes never earn credit.
Overlap uses inclusive line ranges, including a partially shown long line.
These labels miss useful unmodified callers and may reward edits unrelated
to the primary bug. The existing whole-file evidence metrics have a different
denominator and should be interpreted separately.

To compare the same maximum of 210 lines split differently across the top
ten files, run both policies against the same binary and task set.

```sh
python3 benchmarks/swebench.py run --split dev --lines 21 --output target/fixed-dev.jsonl
python3 benchmarks/swebench.py run --split dev --context-lines 210 --output target/shared-dev.jsonl
python3 benchmarks/report.py target/shared-dev.jsonl --baseline target/fixed-dev.jsonl --compare-allocation
```

The comparison requires identical file rankings, queries and edit labels.
The evaluator tracks the remaining budget for each method independently.
For `n` hits left, it first reserves one line per hit in rank order. The
current hit can also spend up to `ceil(extra * (3n + 2) / (5n))` extra lines.
The CLI rounds the deferred amount down instead. Both debit only actual
lines. The header and literal controls can reuse their own unspent lines.
The reported `lines_used` and `bytes` are means of the actual excerpt sums
per query. `short_rankings` counts cases with fewer than ten hits. A fixed
per-file cap cannot spend unused slots on those cases. The shared budget
uses the actual hit count, keeps the focus at most seven lines wide and
can return a null range after the line budget runs out. The same flags
work for `agent`, where line-only input may further restrict the excerpts.

## Direct search with probe arguments

Test the ranker when an agent supplies terse keywords. Pass `--probes recorded`
or `--probes suggested` to **run**. The ranker receives just the first search
argument and, as a separate query, all accepted arguments joined by spaces.
Both search the entire pre-fix tree. The `rg` comparison uses the union of
all fixed strings ordered by match count. Neither search is constrained to
the files returned by ripgrep.

```sh
python3 benchmarks/swebench.py fetch --split dev --probes recorded
python3 benchmarks/swebench.py run --split dev --probes recorded \
  --binary target/release/rr --output target/keywords.jsonl \
  --reference target/before-rr target/keywords-before.jsonl
python3 benchmarks/report.py target/keywords.jsonl --baseline target/keywords-before.jsonl
```

For a paired run, both versions use one set of arguments from the candidate's
selector or from the same archive record. The runner checks that the two empty
queries in sessions without probes return no files. These sessions are misses.
`given_probes` reports the conditional means when only part of the sample has
usable searches. Selection and ripgrep time are outside the direct search timer.
Pass `--sample remaining --transient` for the disjoint remainder.

## Synthetic agent sessions

```sh
python3 benchmarks/swebench.py agent --split dev --output target/agent-dev.jsonl
python3 benchmarks/report.py target/agent-dev.jsonl -k 10
```

After preparing the same trees, replay up to three separate case-sensitive
`rg --json --fixed-strings -C 3` searches using the issue literals. Feed all
events to `rr --stdin` with the complete issue as the query. Validate each
excerpt against the original file and require that all paths were actually
returned by ripgrep. `count` sorts this same candidate pool by total match
count, then path. Overlapping search terms can contribute to more than one
command. `candidate_funnel` counts distinct files after each command,
carrying the last value forward on short sessions. `rg_uncapped_recall`
measures the maximum file recall attainable within this pool.

The count baseline shows a single match with up to three context lines on
each side. Reranking can combine overlapping regions up to the full line
budget. Compare actual bytes in the report. The timings cover the search
subprocesses, including JSON I/O and excluding offline label checks and
Python event counting. This simulates an agent's search choices. It uses
no observed click data or gold-derived queries.

The default `--probes fixed` keeps query selection constant across versions.
To evaluate query selection as well, use the same split with
`--probes suggested`. This asks `rr --suggest --json -n3` for search strings
from the issue text alone, before replaying the same fixed-string commands.
The selector favors the title, inline code, calls and identifier shapes.
The timing includes a separate process for suggestion. Compare the candidate
funnel and total time alongside recall. A larger pool gives the ranker more
opportunities and costs more to process. Compare reranking to `count`
within each pool.

By default `--baseline` requires identical selected probes. Use
`--compare-probes` with two agent runs to compare changes to the selector.
This requires matching issue hashes, context, transport and pre-fix data.
The reported difference includes the effect of changing the candidate pool.
Keep the ranker fixed to isolate selection. The number of changed session
hashes includes any change to the probe source.

To search whole files selected by the same probes, run

```sh
python3 benchmarks/swebench.py agent --split dev --probes suggested --output target/lines-dev.jsonl
python3 benchmarks/swebench.py agent --split dev --probes suggested --transport paths --output target/paths-dev.jsonl
python3 benchmarks/report.py target/paths-dev.jsonl --baseline target/lines-dev.jsonl
```

The paths run combines all `-e` arguments in one `rg -l -0 -F` invocation
and feeds NUL-terminated names to `rr --paths0`. It independently replays
the separate JSON searches to obtain counts and rejects mismatched file
sets. That reference run is excluded from `seconds`. Both transports use
temporary files. Compare `input_bytes` with `json_bytes` for traffic between
processes. These sizes exclude source reads. Whole-file ranking can return
more context per candidate and change the order. The paired passage report
requires identical edit labels and output budgets. It resamples whole
repositories just like the file scores.

For a paired measurement of JSON ingestion, validation and ranking, use a
baseline that accepts the same CLI and produces the same answers. These
examples are four high-volume development streams.

```sh
python3 benchmarks/measure_replay.py --baseline target/before-rr --runs 7 \
  django__django-15315 prometheus__prometheus-13845 \
  django__django-11740 scikit-learn__scikit-learn-13779
```

The candidate selects literals once. Both binaries read the same temporary
file from the beginning on each invocation. The runner checks byte-identical
JSON during warm-up and alternates order. Each measurement includes process
startup and output serialization. It excludes query selection, ripgrep,
event generation and pipe backpressure. The input hash covers the issue
and literals. Ripgrep's traversal order and summary timings can vary.

Pass `--transport paths` to time the same queries using NUL-delimited file
names and whole-file ranking. The Criterion groups `paths/<size>/resolve`
and `paths/<size>/read` separate path parsing and canonicalization from
reopening and reading validated files. These two groups omit ranking.

For a dense JSON stream on generated files, run these commands from the
same directory. Compare the two output arrays before timing. The runner
rewinds the same file before every warm-up and sample.

```sh
export RAYON_NUM_THREADS=3
just corpus target/dense xl 1592642302
rg --no-config --threads=2 --json -C3 -F -e status target/dense/tree >target/dense/events
for bin in target/before-rr target/release/rr
do
    "$bin" --stdin --json 'order status job' target/dense/tree <target/dense/events >"$bin.json"
done
cmp target/before-rr.json target/release/rr.json
python3 benchmarks/measure.py --input target/dense/events --baseline target/before-rr \
    target/release/rr --stdin --json 'order status job' target/dense/tree
```

To isolate sparse validation, put one hit after 4,194,304 short lines in
each of twelve files. The old line table's space usage scales with line
count. This stress case measures that effect separately from typical files.
Repeat with `del row['absolute_offset']` to exercise implicit offsets.

```sh
export RAYON_NUM_THREADS=3
python3 - <<'PY'
import json
from pathlib import Path
root = Path('target/sparse/tree')
root.mkdir(parents=True, exist_ok=True)
with (root.parent / 'events').open('w') as out:
    for i in range(12):
        path = root / f'file{i}.txt'
        with path.open('wb') as f:
            for _ in range(8):
                f.write(b'q\n' * (1 << 19))
            f.write(b'parse_network_packet\ntrailer\n')
        row = dict(path={'text': str(path)}, line_number=(1 << 22) + 1,
                   absolute_offset=1 << 23, lines={'text': 'parse_network_packet\n'})
        print(json.dumps(dict(type='match', data=row)), file=out)
PY
python3 benchmarks/measure.py --input target/sparse/events --baseline target/before-rr \
    target/release/rr --stdin --json parse_network_packet target/sparse/tree
```

## Recorded search arguments

An optional replay uses the [published Verified run](https://github.com/SWE-bench/experiments/tree/main/evaluation/verified/20250726_mini-v1.0.0_gpt-4.1-2025-04-14)
and its public trajectory archive. Prepare the standard trees first. The
additional fetch downloads only the selected Verified trajectories. Every
file is checked against [the SHA-256 manifest](trajectories.sha256).

```sh
python3 benchmarks/swebench.py fetch --split dev --probes recorded
python3 benchmarks/swebench.py agent --split dev --probes recorded --output target/recorded-dev.jsonl
python3 benchmarks/report.py target/recorded-dev.jsonl
```

The manifest covers all 500 Verified tasks, including the 63 in the balanced
sample. The full split has 348 development issues and 152 issues in unseen
repositories. A missing record is an error. To check the disjoint remainder
without keeping hundreds of extra working trees, run

```sh
python3 benchmarks/swebench.py fetch --split dev --sample remaining --probes recorded
python3 benchmarks/swebench.py agent --split dev --sample remaining --probes recorded \
    --transient --resume --output target/recorded-rest-dev.jsonl
cat target/recorded-dev.jsonl target/recorded-rest-dev.jsonl >target/recorded-all-dev.jsonl
python3 benchmarks/report.py target/recorded-all-dev.jsonl
```

Read the initial exploration steps up to the first unsupported command or
edit. Extract up to three distinct plain `grep` arguments from assistant
actions. Discard all paths, flags and other arguments. No recorded command
is run. Replay the strings as case-sensitive fixed searches across the
same pre-fix tree as the synthetic sessions. This tests argument choice
and reranking. The agent may have already browsed the tree before choosing
those words, and a whole-tree replay can return different results from its
original scoped command. This is a separate workload from issue-only search.

Include every sampled Verified case in the split. No usable argument means
zero candidates and a miss. `tasks_with_probes` counts sessions with an
accepted argument, including zero-match searches. `given_probes` also
reports file metrics conditional on an accepted argument when coverage
is incomplete. Keep the full denominator visible.
