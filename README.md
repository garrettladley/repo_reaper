<h1 align="center">repo_reaper</h1>

<br />

<div align="center">
  <!-- Github Actions -->
  <a href="https://github.com/garrettladley/repo_reaper/actions/workflows/general.yml">
    <img src="https://github.com/garrettladley/repo_reaper/actions/workflows/general.yml/badge.svg"
      alt="General Workflow status" />
  </a>
  <a href="https://github.com/garrettladley/repo_reaper/actions/workflows/security_audit.yml">
    <img src="https://github.com/garrettladley/repo_reaper/actions/workflows/security_audit.yml/badge.svg"
      alt="Security Audit Workflow status" />
  </a>
</div>

An information retrieval system that uses natural language queries to return relevant files from a repository.


## Ranking

The default `code` ranker combines filename, path, identifier, symbol, comment
and content matches. An explicit path or a request for tests or documentation
changes how it weights those files. In a multi-line issue the first nonempty
line carries more weight. It keeps at most 128 matching terms by weighted
inverse document frequency and uses a stable path tie-breaker. Quoted phrases
in single-line searches get a bounded proximity bonus.

`rr -r bm25-proximity` selects the earlier ranker. Use `--help` for the other
algorithms. Files with unfamiliar extensions retain exact terms and identifier
components without requiring a parser. Recognized prose is stemmed.

See [the benchmark protocol](benchmarks/README.md) for reproducing issue
localization, procedural workloads, latency and peak memory measurements.

## Tracing

Build the CLI with `cargo build --release --bin rr --features tracing`. The
default build has no tracing dependency. With this feature, `--trace` or
`RR_TRACE=info` writes phase durations and counts to stderr. Use
`RR_TRACE=debug` for document reads and parsing, and `RR_TRACE=trace` for
tokenization. The latter two can produce many events. These spans omit the
query, file paths and source text. Report uninstrumented timings separately.

```sh
RAYON_NUM_THREADS=3 target/release/rr --trace -d crates 'where are terms ranked'
```

Libraries expose the same `tracing` feature. The application installs the
subscriber. The verified inner loops have no instrumentation.

## Correctness

An index lookup must never drop a file the regex matches. That is checked at
five levels:

| Level | Where | Run |
| --- | --- | --- |
| Unit | next to the code | `just test` |
| Property (quickcheck) | `crates/regex-plan/tests/property.rs`, `crates/regex-search/tests` | `just test` |
| Hypothesis (hegel) | `crates/regex-plan/tests/hypothesis.rs` | `just test` |
| Fuzz (libFuzzer) | `fuzz` | `just fuzz plan_soundness 60` |
| Proof (Verus, Aeneas) | `verification` | `just verify` |

The proofs cover `plan-kernel` (a plan admits every document containing a
match) and `postings-kernel` (merges are exact). Translating a parsed regex into
a kernel `Shape` and reading postings are tested, not proved.

## Local indexes

Use `rr --index-dir .rr "query"` to reuse a ranked index across runs.
The directory is excluded from the indexed tree. The cache compares the
current visible paths and file contents on each invocation, including changes
to ignore rules. Use `--reindex` to force a rebuild. Changed files retire old
postings in one batch. Extensive changes switch to the streaming builder.
Temporary files are renamed over a single checksummed snapshot. Concurrent
edits can still race a scan, so consistent measurements require a stable tree.

One-shot searches read only the requested term blocks when the ranker can
use that projection. Cosine norms, query likelihood, feedback and interactive
search require the complete index. Interactive search coalesces file events
and reconciles on the next query. Query logging is opt-in with
`--query-log PATH`. Keep logs outside the corpus.
