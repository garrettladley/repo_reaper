# Timing and memory

Start with the [setup](../README.md#quick-start). The examples compare
`target/release/rr` with a saved binary at `target/before/rr` and use this fixture:

```sh
just corpus target/example medium 1592642302
```

Unless noted, each paired tool discards a warm-up, alternates launch order and
reports wall time, CPU time and peak resident memory per process. Filesystem
caches are warm. Keep separate cache directories for binaries with different
snapshot formats.

| Question | Tool |
| --- | --- |
| How long does one command take? | [`command`](#single-commands) |
| Does a change help on real projects? | [`repos`](#real-projects) |
| Is the saved index faster, also after edits? | [`cache`, `edits`](#saved-indexes) |
| How fast are many searches in a session? | [`repeat`, `latency`](#repeated-searches) |
| How does regex output behave under pressure? | [`regex`, `regex_batch`](#regex) |
| What does ranking piped ripgrep results cost? | [`replay`](#piped-results) |
| What does choosing an excerpt cost? | [`excerpts`](#excerpts) |
| Does a trained build help? | [`pgo`](#profile-guided-builds) |

## Single commands

```sh
python3 -m benchmarks.timing.command --runs 7 --baseline target/before/rr \
  target/release/rr -d target/example/tree 'order status job'
```

Without a cache directory, each process builds its index from scratch. Pass
`--first-byte` to include pipe startup and report `first_ms` as well. Use a
pattern with hits and the same output order, because the position of the first
matching file matters.

To measure the memory cost of discarding large binaries, search one text file
beside four sparse 64 MiB files. Check that both searches return only the text file.

```sh
python3 -m benchmarks.timing.stress binaries target/assets
target/before/rr reschedule_service target/assets --json
target/release/rr reschedule_service target/assets --json
python3 -m benchmarks.timing.command --runs 11 --baseline target/before/rr \
  target/release/rr reschedule_service target/assets --json
```

## Real projects

After a direct [issue run](../issues/README.md), time one tree per repository:

```sh
RAYON_NUM_THREADS=1 python3 -m benchmarks.timing.repos target/dev.jsonl \
  --baseline target/before/rr --binary target/release/rr --runs 7 > target/timings.json
```

The tool takes the upper median tree by bytes, breaking ties by task ID, without
looking at rankings or times. The default query is the full issue. Also try
`--query literals` for short searches. There is no saved index.

Warm-up output must be byte-identical. For a deliberate change to ranking or
display, pass `--allow-output-change` and compare retrieval separately. The report
keeps every sample, program and output hashes, and the geometric mean of the
candidate/baseline median ratios. Below one is a reduction. Read the worst ratio
and individual projects alongside the mean.

## Saved indexes

```sh
python3 -m benchmarks.timing.cache --runs 9 --baseline target/before/rr \
  target/release/rr target/example/tree 'order status job'
python3 -m benchmarks.timing.cache --runs 9 --frozen \
  target/release/rr target/example/tree 'order status job'
```

Each binary gets a private directory. Warm-up JSON must match the baseline's fresh
answer and warm lookups must not rewrite the snapshot. The index size is recorded.
`--frozen` interleaves validating and frozen reads of one snapshot. Report the two
modes separately.

Time the first cached search after an edit on a private generated tree:

```sh
cargo build --locked --release -p repo-reaper-workload
python3 -m benchmarks.timing.edits --scale xl --baseline target/before/rr --runs 7
python3 -m benchmarks.timing.edits --scale large --edits 64 --runs 7
```

Edits change the bytes but keep the length and timestamps. Before timing, both
binaries must match a fresh search as a term appears and disappears. Generation
and edits are outside the timer.

## Repeated searches

`repeat` compares separate commands with one streaming worker on a stable tree.

```sh
python3 -m benchmarks.timing.repeat target/release/rr target/example/eval.json --count 16
python3 -m benchmarks.timing.repeat target/release/rr target/example/eval.json --regex --count 16
python3 -m benchmarks.timing.repeat target/release/rr target/example/eval.json --count 16 \
  --index-dir target/example-cache
```

Batch output must match the individual searches. Times include startup and the
first index build. Individual searches are summed, with their maximum peak memory.
`--index-dir` includes snapshot validation. `--baseline` times two batch
implementations after checking both. The regex set cycles through literals, word
boundaries, alternatives and variable-length classes, using up to 16 identifier
queries. Use `--count 4` for a micro tree.

`latency` keeps the process running and submits one request at a time.

```sh
python3 -m benchmarks.timing.latency --regex --evaluation target/example/eval.json
python3 -m benchmarks.timing.latency --regex --directory crates 'fn analyze' 'impl Config' 'fn new\('
```

Every response is checked against a one-shot search. The first request includes
process launch and is reported separately. The p95 pools all later requests from
the measured runs and depends on the mix and order of queries. Drop `--regex` for
ranked queries. A ranked `--index-dir` measures a prewarmed cache. Keep it outside
the corpus and measure different binaries separately.

## Regex

Output under memory pressure:

```sh
python3 -m benchmarks.timing.regex --baseline target/before/rr --runs 7
python3 -m benchmarks.timing.regex --oversized --baseline target/before/rr --runs 9
```

The default covers 48 files with 1,179,648 one-character matches, and 32 files
just over 1 MiB with one match each. `--oversized` puts a hit across the 64 MiB
boundary in two files, starting with a split UTF-8 scalar, and searches with an
exact literal and a variable-length pattern. The warm-up compares row counts and
output digests. Timed runs format and write to the null device. This tests ordered
output independently of the candidate planner.

Replay an ordered bank from the [mixed fixture](../generated/README.md#exact-lookups-on-mixed-source)
through one fresh process per sample:

```sh
RAYON_NUM_THREADS=1 python3 -m benchmarks.timing.regex_batch \
  target/mixture/eval.json --baseline target/before/rr --count 12288 --runs 5
```

Queries are escaped as literal regexes. Use `--patterns bank.jsonl` for one
JSON-encoded regex per line. The warm-up needs one JSON array per input and equal
digests. Timed runs drain the pipe and report the first response, last output and exit.

## Piped results

Time ingestion, validation and ranking of ripgrep results on [prepared issues](../issues/README.md).
These are four high-volume development streams.

```sh
python3 -m benchmarks.timing.replay --baseline target/before/rr --runs 7 \
  django__django-15315 prometheus__prometheus-13845 \
  django__django-11740 scikit-learn__scikit-learn-13779
```

The baseline must accept the same CLI and return the same answers. The candidate
selects literals once, and both binaries read the same file. Times include startup
and output but exclude query selection, ripgrep and pipe backpressure. The input
hash covers the issue and literals. Ripgrep's traversal order and summary timings
can vary. Pass `--transport paths` for NUL-delimited names and whole-file ranking.

For a dense stream, check that the answers match before timing:

```sh
just corpus target/dense xl 1592642302
rg --no-config --threads=2 --json -C3 -F -e status target/dense/tree > target/dense/events
for bin in target/before/rr target/release/rr; do
  "$bin" --stdin --json 'order status job' target/dense/tree < target/dense/events > "$bin.json"
done
cmp target/before/rr.json target/release/rr.json
python3 -m benchmarks.timing.command --input target/dense/events --baseline target/before/rr \
  target/release/rr --stdin --json 'order status job' target/dense/tree
```

For sparse validation, place one hit after 4,194,304 short lines in each of twelve
files. This isolates memory use that grows with line count. Run from the directory
where the events were generated, and repeat with `--implicit-offsets` in a new
directory to omit byte offsets.

```sh
python3 -m benchmarks.timing.stress sparse-hits target/sparse
python3 -m benchmarks.timing.command --input target/sparse/events --baseline target/before/rr \
  target/release/rr --stdin --json parse_network_packet target/sparse/tree
```

## Excerpts

```sh
python3 -m benchmarks.timing.excerpts --binary target/release/rr --baseline target/before/rr --runs 9
```

This times reading and selecting a range on a frozen snapshot. Both binaries need
`--frozen-index`. Output must match the build and the other binary. The inputs are
eight million blank lines before a match, a direct line reference, repeated
identifiers with CRLF, and one long line. `dense` can stop at the first line.
`partial` adds a filename-only term and `late` a term on the last line, so both
force a full scan. [Excerpt quality](../issues/README.md#excerpts-within-a-file) is
measured separately.

## Criterion

`just bench-scale` runs micro and small trees by default. The five sizes hold 16,
128, 1,024, 4,096 and 16,384 files, generated before timing from sixteen templates.
Set `RR_SEED` to change the default seed, 1592642302.

```sh
just bench-scale medium 'rank/medium/bm25-proximity/common' --noplot
just bench-scale medium 'cache/medium/(rebuild|full|projected|frozen)' --noplot
just bench-scale micro '^source/' --noplot
```

| Group | Measures |
| --- | --- |
| `projection/SIZE/{absent,common,issue}` | Cloning a resident corpus, serial analysis, the requested postings and drop |
| `rank` | Ranking with a reused index and analyzed query |
| `cache` | Lexical snapshot rebuilds with persistence, and full or three-term reads that validate sources. `frozen` skips validation. Excludes ranking |
| `source` | Whole and chunked reads of small and large text, split UTF-8 and a binary with an early NUL |
| `regex/SIZE/first` | The first search, with filter construction |
| `regex-warm/SIZE/{literal,variable,missing,short}` | Compilation and matching in a prepared session. `variable` targets a declaration on the default seed |
| `paths/SIZE/{resolve,read}` | Path resolution, and reopening validated files. Excludes ranking |
| `passage/SIZE` | Excerpt selection in memory |

Build groups include reads, analysis and drop. A filtered run can still build the
fixture and index once. Generated labels check plumbing and scale, not real relevance.

### Replay queries in memory

Time a complete top-ten pass over either generator's evaluation JSON:

```sh
RR_REPLAY="$PWD/target/mixture/eval.json" RAYON_NUM_THREADS=1 \
  cargo bench --locked -p repo-reaper-core --bench replay -- '/all/'
```

Use `/plain/` or `/phrase/` for queries without or with parsed phrases. They overlap
the full pass. One iteration visits every query in order, so report time **per pass**
or queries per second. Large fixtures need at least ten passes per group plus warm-up.

Timing includes scoring, selection, result paths and drop. It excludes traversal,
indexing, query analysis, excerpts and JSON. The fixture needs a materialized
`local_root`. Git ignores are off and skipped files are rejected. Use the same
fixture for both binaries and record its digest from `mix.json` when available.

## Profile-guided builds

Install the matching `llvm-tools-preview` rustup component or pass its
`llvm-profdata` with `--profdata`. Use a fresh output directory and no custom Rust
compiler flags.

```sh
export CARGO_BUILD_JOBS=2 RAYON_NUM_THREADS=3
python3 -m benchmarks.timing.pgo target/guided
just corpus target/pgo-eval xl 1592642302
python3 -m benchmarks.timing.command --runs 9 --baseline target/guided/rr-release \
  target/guided/rr-pgo --json -d target/pgo-eval/tree 'order status job'
python3 -m benchmarks.timing.latency --runs 9 --baseline target/guided/rr-release \
  --binary target/guided/rr-pgo --regex --evaluation target/pgo-eval/eval.json
```

The release, instrumented and optimized builds share the host target, locked
dependencies and features. `--minimal` drops the parsers from all three. Training
runs thirteen workloads on a medium tree with seed `0xCAFEF00D`. No issue or label
enters the profile. A check on a small tree with seed `0x5EEDCAFE` compares output
digests and single responses against batch prefixes. `report.json` records compiler
versions, flags, sizes, profile counts and digests. Build times can include reused
dependencies.

Keep the uninstrumented binary as the reference and re-measure on separate inputs
before adopting a profile, since workloads with different branches can regress.
The locked `cc` dependency keeps Rust profiling flags away from native compilers
with incompatible formats. Discard profiles from failed runs.
