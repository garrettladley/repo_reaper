# Generated workloads

Two local workloads that need no downloads of their own: a seeded check of the
search implementation, and exact lookups sampled from trees you already prepared.
Start with the [setup](../README.md#quick-start).

## Seeded search and replay

The Rust example checks ranking, index projections, regex filters and excerpt
selection in memory. Run a complete cycle:

```sh
mkdir -p target/replay
just perf-fuzz --seed 1592642302 --check-only --suite ir --cases 608 \
  --small 1024 --large 4096 --fields \
  > target/replay/ir.jsonl 2> target/replay/ir.log
just perf-fuzz --seed 1592642302 --check-only --suite agent --cases 288 \
  --small 16384 --large 131072 \
  > target/replay/agent.jsonl 2> target/replay/agent.log
python3 -m benchmarks.generated.fuzz_report target/replay/ir.jsonl --log target/replay/ir.log
python3 -m benchmarks.generated.fuzz_report target/replay/agent.jsonl --log target/replay/agent.log
```

Each case generates **two** inputs with different byte budgets. Across 32 language
profiles, a cycle covers 19 retrieval families (608 pairs) or 9 issue families (288
pairs), so these commands check 1,792 inputs. More seeds change the examples. A
profile only controls surface syntax, and excerpts can be truncated or malformed
on purpose.

The oracle compares ordered paths and score bits with full scoring and sorting, for
the default ranker and BM25 proximity. It also checks the regex filter against
actual matches and literal labels against the bytes. Reports show retrieval for the
larger input.

- **Retrieval.** A file is relevant if it contains the planted literal, though the
  query may use other words. Macro precision divides by the number of results
  returned, with zero for none. Cases with no relevant file are counted separately
  and stay out of the positive-query means.
- **Issue localization.** An issue starts eight predefined search slots. A step can
  only use a private name already seen in the issue, a returned path or visible
  source. Unavailable requests earn no new credit. Measure the first search
  separately from the whole script. File recall counts changed paths, span recall
  counts edits touched by any excerpt, and focus recall counts edits touched by one
  selected line per result. Ranked excerpts use at most 21 lines. Regex and literal
  searches use the first matching region per file. The script does not predict how a
  model would search or whether a patch would pass tests.

### Compare two builds

```sh
just perf-fuzz --seed 1592642302 --suite both --cases 24 --small 1024 \
  --large 4096 --samples 3 --deep --save-all --out target/replay/inputs \
  > target/replay/before.jsonl 2> target/replay/before.log

# After changing the implementation
just perf-fuzz --replay target/replay/inputs --samples 3 --deep \
  > target/replay/after.jsonl 2> target/replay/after.log
python3 -m benchmarks.generated.fuzz_report target/replay/after.jsonl \
  --log target/replay/after.log --baseline target/replay/before.jsonl
```

Use a new capture directory per campaign. A capture holds both trees, the queries,
labels, index mode and result limit, and its BLAKE3 digest identifies the pair even
if the generator changes. Pass one file to `--replay` for a single regression.
Without `--save-all`, only failures and timing candidates are saved. The report
checks completion of its primary input and gives the size of the matched subset, so
check both logs. Add `--json` for programs.

Each process uses one Rayon thread. To split a cycle four ways, use `--stride 4`
with `--start` 0 to 3, and 152 cases per process for retrieval or 72 for issues.
Concatenate the JSONL files and pass one `--log` per process. Prefer serial runs for
latency. Inputs are deterministic for a fixed generator version, but timings depend
on the host.

### Timing alarms

By default three samples alternate the two input sizes. `--deep` adds a full build,
feedback and a one-file replacement. A growth alarm needs 1.5 times as many input
units, 100 µs at the larger size and twice the time per unit, in both the medians
and at least two thirds of the pairs. Units depend on the stage and appear in each
result. A separate alarm marks stages over 10 ms. Adjust these with `--floor-us`,
`--factor`, `--samples` and `--slow-us`. An alarm invites investigation. Only a
failed check exits with an error. CI skips timing.

The [Lean model](../../verification/aeneas/PostingsKernel/Discovery.lean) checks cycle
coverage, shard separation, evidence updates, threshold arithmetic and distinct
credit. Tests connect these properties to the generator and scorer. The proof does
not predict search quality, input diversity or wall time.

### Mutate the inputs

```sh
just fuzz generated_search 120 1592642302
just fuzz generated_edits 120 1592642302
just fuzz batch_filters 120 1592642302
```

The first two decode at most 17 bytes into a seed and scenario. The edit target
compares a resident index with a rebuild after each edit, and the high seed bit
selects prepared reverse postings. The 12-byte filter target places a guaranteed
match across or near a 16 KiB boundary. Mutation order depends on the host and the
starting corpus, so keep the failing bytes from `fuzz/artifacts` to reproduce one.

## Exact lookups on mixed source

The template fixture from `just corpus` repeats up to 64 distinct queries. For a
larger set, sample real source from the three balanced development panels. First
[run each panel](../issues/README.md#additional-sources), saving the direct outputs
under `target/swe` beside the prepared trees.

```sh
python3 -m benchmarks.generated.mix target/swe/dev.jsonl target/swe/fixes-dev.jsonl \
  target/swe/qa-dev.jsonl > target/sources.json
just mix target/mixture huge target/sources.json 1592642302
RAYON_NUM_THREADS=1 target/release/rr --evaluate --eval-format json \
  --eval-data target/mixture/eval.json --respect-gitignore false \
  --top-n 10 > target/mixture-report.json
python3 -m benchmarks.generated.mix_report target/mixture target/mixture-report.json
```

The manifest takes one median-sized revision per project and discards tasks, answers
and rankings. A record holds a two-part repository name, a root of regular UTF-8
files, a base revision, and file and byte counts. Other trees can use this format.
The generator rejects symlinks, special files and changed counts.

- The five standard sizes work here, plus `xxl` (65,536 files), `huge` (131,072) and
  `all`. Seeded rounds across projects pick the files. File sets nest across scales,
  and queries are labeled anew for each tree.
- Each file offers at most one identifier and one quoted fragment until the pools
  fill. Identifiers match whole words of alphanumeric characters and underscores.
  Fragments match anywhere on a line. Both are case-sensitive. An independent byte
  search labels every matching file and line.
- Queries matching more than ten files or 64 lines are dropped. The two kinds
  interleave, up to one query per file on average and 16,384 in total. This measures
  selective lookup, so report it separately from the issue and Q&A panels.
- `mix.json` records the seed, files per project, bytes, extensions, query count and
  a BLAKE3 digest of the ordered paths and bytes. The tree and `eval.json` contain
  upstream source. Keep them local.

After freezing a design, use `--split test` with the three balanced test runs. The
builder checks each project's hash and refuses to mix splits.

`mix_report` recomputes query means at cutoffs 1, 5 and 10. `--baseline previous.json`
needs a run on the same fixture with matching file counts, query shapes and labels.
A count check cannot detect an in-place edit, so regenerate the fixture to verify its
digest. Pass `--seen earlier/eval.json` per earlier query bank to count repeated
strings, ignoring case. A new string can still come from a familiar project.

For each project and extension, the report divides the distinct labeled query/file
pairs found in the first k results by all labeled pairs. A separate mean gives equal
weight to each project with a label. Extensions do not identify a language reliably.
