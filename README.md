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
