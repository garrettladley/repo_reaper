# Seeded search and replay

Use the Rust example to check ranking, index projections, regex filters and
excerpt selection in memory. After Cargo has built the dependencies, the
cases need no checkout, model or network access. Run from the workspace root.

## Check a complete cycle

```sh
mkdir -p target/replay
just perf-fuzz --seed 1592642302 --check-only --suite ir --cases 608 \
  --small 1024 --large 4096 --fields \
  >target/replay/ir.jsonl 2>target/replay/ir.log
just perf-fuzz --seed 1592642302 --check-only --suite agent --cases 288 \
  --small 16384 --large 131072 \
  >target/replay/agent.jsonl 2>target/replay/agent.log
python3 -B benchmarks/report_fuzz.py target/replay/ir.jsonl --log target/replay/ir.log
python3 -B benchmarks/report_fuzz.py target/replay/agent.jsonl --log target/replay/agent.log
```

Each ID generates **two** inputs with different source byte budgets. Across
32 language profiles, one cycle covers 19 retrieval families (608 pairs) or
9 issue families (288 pairs). The two commands check 1,792 inputs. Increasing
the seed count changes the examples. A profile controls surface syntax, and
the excerpts can be truncated or intentionally malformed.

The oracle compares ordered paths and score bits with full scoring and sorting
for the default ranker and BM25 proximity. It checks the regex admission filter
against actual matches and checks literal file labels against the bytes.
Both inputs are checked. Reports show retrieval for the larger input.

- **Retrieval.** File relevance means the file contains the planted literal.
  The query may use different wording. Macro precision divides by the number of
  results returned, with zero for an empty result. Cases with no relevant file
  have their own count and do not enter the positive-query means.
- **Issue localization.** A generated issue starts eight predefined search
  slots. A private name must first appear in the issue, a returned path or
  visible source before a step can use it. Unavailable requests earn no new
  credit. Measure the first search separately from the complete script.
  File recall counts distinct changed paths. Span recall counts edits touched
  by any excerpt. Focus recall counts edits touched by one selected line per
  result. Ranked excerpts use at most 21 lines. Regex and literal searches use
  the first matching region of each file. The script does not predict how a
  model will choose searches or whether a patch will pass tests.

## Capture and compare

```sh
just perf-fuzz --seed 1592642302 --suite both --cases 24 --small 1024 \
  --large 4096 --samples 3 --deep --save-all --out target/replay/inputs \
  >target/replay/before.jsonl 2>target/replay/before.log
python3 -B benchmarks/report_fuzz.py target/replay/before.jsonl --log target/replay/before.log

# After changing the implementation
just perf-fuzz --replay target/replay/inputs --samples 3 --deep \
  >target/replay/after.jsonl 2>target/replay/after.log
python3 -B benchmarks/report_fuzz.py target/replay/after.jsonl \
  --log target/replay/after.log --baseline target/replay/before.jsonl
```

Use a new capture directory for each campaign. The input file includes both
source trees, queries, labels, index mode and result limit. Its BLAKE3 digest
identifies the pair even if the generator later changes. Pass one file to
`--replay` for a single regression. Without `--save-all`, the runner saves
failures and timing candidates only. Compare the two complete logs first.
The report checks completion for its primary input and reports the size of
the matched subset. Add `--json` for programmatic output.

Each process uses one Rayon thread. To partition a cycle among four processes
use `--stride 4` with `--start` 0, 1, 2 and 3, and 152 cases per process for
retrieval or 72 for issues. Concatenate the four JSONL files and pass one
`--log` per process. Prefer serial runs for latency. Input bytes are
deterministic for a fixed generator version. Timings and mutation order depend
on the host and the fuzzer's starting corpus.

## Interpret timing alarms

The default timing run alternates the two input sizes over three samples.
`--deep` also measures a full build, feedback and a one-file replacement.
A growth alarm requires at least 1.5 times as many input units, at least
100 µs at the larger size, and at least twice the time per unit. Both the
medians and at least two thirds of paired samples must meet those conditions.
Units depend on the stage and appear in each result. The separate slow-stage
alarm defaults to 10 ms. Use `--floor-us`, `--factor`, `--samples` and
`--slow-us` to adjust these settings. A slow stage invites investigation.
Only a failed check makes the harness exit with an error. CI skips timing.

The [Lean model](../verification/aeneas/PostingsKernel/Discovery.lean)
checks cycle coverage, shard separation, evidence updates, threshold
arithmetic and distinct credit. Tests connect these properties to the
executable generator and scorer. The proof does not predict search quality,
input diversity or wall time.

## Mutate the inputs

```sh
just fuzz generated_search 120 1592642302
just fuzz generated_edits 120 1592642302
just fuzz batch_filters 120 1592642302
```

The first two targets decode at most 17 bytes into a seed and scenario.
The edit target compares a resident index with a rebuild after each edit.
The high seed bit selects prepared reverse postings. The 12-byte filter
target places a guaranteed match across or near a 16 KiB boundary. Keep the
exact failing bytes from `fuzz/artifacts` to reproduce a failure independently
of future mutations.
