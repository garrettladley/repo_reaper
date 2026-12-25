# Issue retrieval

This is a **localization** benchmark. It measures whether a search finds the
files and lines changed by a fix. It does not grade patches or tests, or use
observed clicks. Start with the [setup](../README.md#quick-start).

```sh
python3 -m benchmarks.issues fetch --split dev
python3 -m benchmarks.issues prepare --split dev
python3 -m benchmarks.issues run --split dev --output target/dev.jsonl
python3 -m benchmarks.issues.report target/dev.jsonl -k 10
```

`fetch` pins the datasets by revision and SHA-256, then gets shallow bare Git
objects for the base commits. Later steps work offline. Use a fresh `--cache`
when changing the extraction rules.

For a paired comparison, repeat `run` with a new output and pass
`--baseline target/dev.jsonl` to the report. Use `--binary PATH` for a frozen
binary, `--algo NAME` for a named ranker and `--resume` after an interrupted run.

## Protocol

**Tasks.** [Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified)
and [Multilingual](https://huggingface.co/datasets/SWE-bench/SWE-bench_Multilingual)
supply the issue, repository, pre-fix commit and reference patch. Take up to six
tasks per repository in ascending order of the SHA-256 of the instance ID.
Repositories whose name's SHA-256 is divisible by three form the development
split: 83 tasks in 19 repositories. The test split has 182 tasks in 34 others.
These are custom splits of public test data, not official benchmark scores.

**Files.** Materialize regular UTF-8 blobs through 1 MiB, including tests,
fixtures and docs. Exclude files containing NUL, ignore-control files, links and
submodules. Every method uses the same tree. A missing gold file is a miss.

**Isolation.** Ignore rules are disabled. An empty `.git` directory beside each
tree also stops older binaries from finding the surrounding checkout's rules,
and an empty home hides global excludes. Runs with different policies cannot be
combined.

**Document counts.** A run is rejected if the evaluator skipped documents, used
ignore rules or indexed a different number of files than were materialized.
`checked_file_counts` reports how many issues had these counters. Older
references omit them. The check assumes that indexed paths are unique and inside
the tree. Keep inputs immutable during a run.

**Queries.** All searches come **only from the problem statement**: its first
nonempty line, the complete text, and up to three case-sensitive literals chosen
by identifier shape, code formatting, title presence and repetition. No patch,
hint, new source or label enters a query. The evaluator receives empty relevance lists.

**Ripgrep baseline.** This ORs the same literals as fixed strings and sorts files
by match count, then path. The ordering is a benchmark heuristic. Uncapped recall
and the mean candidate count show how much a reranker could recover and how much
it would have to read.

**Labels.** Relevant files are the distinct existing text files changed by the
fix. New files, binary diffs and pure renames do not count. Old-side line ranges
are recorded, with insertions anchored to the preceding line or line 1. A changed
file can be incidental, and useful unchanged files are unjudged.

**Scores.** At cutoff k with H hits and G gold files, precision is H/k, recall is
H/G and F1 is 2H/(k+G). AP divides the sum of precision at hit ranks by G. MRR
uses the first hit. Binary nDCG divides the sum of 1/log2(rank+1) at hit ranks by
its ideal value. Each file earns credit once and empty results score zero.

**Aggregation.** The outer fields weight tasks equally. `repo_mean` averages each
repository's tasks first, then weights repositories equally. Paired reports check
that tasks and inputs match, count recall wins and losses, and give 95% percentile
intervals from 2,000 seeded resamples of whole repositories. The intervals do not
account for repeated tuning on the development set.

**Task time.** Each row covers startup, one fresh index, three searches and JSON
output. It excludes preparation and ripgrep. Use the [timing tools](../timing/README.md)
for latency and memory claims.

## Remaining tasks

`--sample remaining` selects the tasks beyond the six-per-repository cap, with
the same split and labels. `--sample all` covers all 800 issues at 799 revisions.
Development has 332 additional issues and test has 203. No repository crosses
splits, but one development repository supplies 231 issues in the full set.
Treat the additional development issues as a within-repository check, report
`repo_mean` alongside task means, and keep the balanced results visible.

```sh
python3 -m benchmarks.issues fetch --split dev --sample remaining
python3 -m benchmarks.issues run --split dev --sample remaining --transient \
  --binary target/release/rr --context-lines 210 --output target/rest-dev.jsonl \
  --reference target/before/rr target/before-rest-dev.jsonl --resume
python3 -m benchmarks.issues.report target/rest-dev.jsonl --baseline target/before-rest-dev.jsonl
```

`--transient` keeps prepared trees and materializes each missing one only while
it is needed. `--reference` runs a second binary on the same tree and queries,
alternating order per issue, with its default file ranker and no excerpts.
Do not compare task times when only one side produces excerpts. To report on a
whole split, concatenate two disjoint runs made with identical binaries and settings.

## Issue formatting

Add `--formats` to a direct `run` with fixed probes to search eight queries per
issue in one batch.

```sh
python3 -m benchmarks.issues run --split dev --formats --output target/formats-dev.jsonl
python3 -m benchmarks.issues.report target/formats-dev.jsonl
```

The five extra queries add a request, Markdown heading, XML tag or email subject,
or collapse whitespace. Compare each with `issue` and keep the scores separate.
They are dependent observations of **one** issue. Collapsing whitespace can
damage code, and changes nothing in some single-line issues. Use `--formats` for
both executables in a paired comparison.

## Additional sources

Two optional panels use the same split rule, isolation, cutoff and probes. Their
projects are disjoint from each other and from the original suite. Respect the
licenses of the sources and never run their setup, solution or verifier scripts.

```sh
for suite in fixes qa; do
  python3 -m benchmarks.issues fetch --suite "$suite" --split dev
  python3 -m benchmarks.issues prepare --suite "$suite" --split dev
  python3 -m benchmarks.issues run --suite "$suite" --split dev \
    --output "target/$suite-dev.jsonl"
  python3 -m benchmarks.issues agent --suite "$suite" --split dev \
    --probes suggested --context-lines 210 --output "target/$suite-agent-dev.jsonl"
  python3 -m benchmarks.issues.report "target/$suite-dev.jsonl"
done
```

- `fixes` draws on [Kotlin 2.0](https://github.com/Kotlin/kotlin-swe-bench),
  [SWE-bench Pro](https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro) and
  [MultiLang](https://huggingface.co/datasets/SWE-bench-Live/MultiLang), using
  tasks whose solution changes an existing file. Projects go to the first
  eligible source after reserving those in the other suites. From MultiLang, take
  six projects per language by the SHA-256 of the lowercase name. Take up to two
  issues per project by the hash of the source-qualified ID. This gives 52
  development tasks on 34 projects and 81 test tasks on 50. `remaining` and `all`
  stay within these projects. A public fork supplies the archived crawler task's
  exact base object.
- `qa` uses the 124 prompts and pinned revisions of
  [SWE-Atlas-QnA-AA](https://huggingface.co/datasets/ArtificialAnalysis/SWE-Atlas-QnA-AA).
  A path in the reference answer counts only if it has a directory and an
  extension, exists at the revision, and its basename is absent from the question,
  ignoring case. Report how many questions have such evidence before ranking.
  These sparse labels measure recovery of cited files. They cannot establish
  answer quality or excerpt accuracy, so keep them separate from fix scores and
  omit excerpt flags on direct runs.

Rankers see only the prompt and source tree. Pass `--language cs` or
`--dataset kotlin` to the report for a subgroup. Revisions live in
[`datasets.py`](datasets.py) and checksums in [`datasets.sha256`](datasets.sha256).

## Excerpts within a file

Add a line budget to score the returned ranges. This compares 210 lines divided
evenly over ten files with the same maximum shared between them.

```sh
python3 -m benchmarks.issues run --split dev --lines 21 --output target/fixed-dev.jsonl
python3 -m benchmarks.issues run --split dev --context-lines 210 --output target/shared-dev.jsonl
python3 -m benchmarks.issues.report target/shared-dev.jsonl \
  --baseline target/fixed-dev.jsonl --compare-allocation
```

The runner checks byte and line offsets against the pre-fix files. The controls
use the same ranked paths and limits, including 4,096 bytes per file. `head`
starts at line 1. `first` centers the first occurrence of an issue literal and
falls back to the head.

`hit` is whether any range overlaps a change. `file_recall` counts gold files with
a localized change. `edit_recall` is the fraction of changed blocks covered,
averaged per issue. A block is a run of consecutive deletions or replacements, or
an insertion's anchor line. Context lines never earn credit. Overlap uses
inclusive line ranges, even for a partially shown long line. These labels miss
useful unmodified callers and can reward incidental edits. Whole-file evidence
metrics have a different denominator.

`--compare-allocation` requires identical rankings, queries and labels. With `n`
hits left, the shared budget reserves one line per hit, and the current hit may
spend up to `ceil(extra * (3n + 2) / (5n))` more. The CLI rounds the deferred
amount down instead. Only lines actually returned are charged, per method. The
focus is at most seven lines and a range can be null once the budget runs out.
`lines_used` and `bytes` are mean totals per query. `short_rankings` counts
queries with fewer than ten hits, whose unused fixed slots cannot be spent.

## Agent sessions

`agent` replays up to three case-sensitive `rg --json --fixed-strings -C 3`
searches, then pipes the events to `rr --stdin` with the complete issue as query.
It simulates search choices and uses no gold-derived queries.

```sh
python3 -m benchmarks.issues agent --split dev --output target/agent-dev.jsonl
python3 -m benchmarks.issues.report target/agent-dev.jsonl
```

Every excerpt is checked against its file, and every path must have come from
ripgrep. `count` sorts the same candidates by total matches, then path, and shows
one match with its context. Overlapping terms can count in several commands.
Reranking may return more text, so compare bytes. `candidate_funnel` counts
distinct files after each command, carrying the last value forward in short
sessions. `rg_uncapped_recall` is the best recall possible within the pool. Times
cover the search subprocesses and JSON I/O, not label checks or event counting.

### Choosing the probes

- `--probes fixed` (default) holds the queries constant across versions.
- `--probes suggested` asks `rr --suggest --json -n3` for strings from the issue
  alone. Times include that process. A larger pool gives more opportunities and
  costs more, so compare the funnel and time as well as recall.
- `--probes recorded` uses [archived arguments](#recorded-arguments).

`--baseline` requires identical probes. To compare selectors, keep the ranker
fixed and pass `--compare-probes`. The difference then includes the changed
candidate pool. The count of changed session hashes includes a change of probe source.

### Ranking whole files

```sh
python3 -m benchmarks.issues agent --split dev --probes suggested --output target/lines-dev.jsonl
python3 -m benchmarks.issues agent --split dev --probes suggested --transport paths \
  --output target/paths-dev.jsonl
python3 -m benchmarks.issues.report target/paths-dev.jsonl --baseline target/lines-dev.jsonl
```

The paths run uses one `rg -l -0 -F` command and feeds NUL-terminated names to
`rr --paths0`. An untimed JSON search supplies the counts and must find the same
files. Both transports use temporary files. `input_bytes` and `json_bytes` compare
traffic between processes, excluding source reads.

### Recorded arguments

This replays searches from a [published Verified run](https://github.com/SWE-bench/experiments/tree/main/evaluation/verified/20250726_mini-v1.0.0_gpt-4.1-2025-04-14).
Every trajectory is checked against the [SHA-256 manifest](trajectories.sha256).
Prepare the standard trees first.

```sh
python3 -m benchmarks.issues fetch --split dev --probes recorded
python3 -m benchmarks.issues agent --split dev --probes recorded --output target/recorded-dev.jsonl
python3 -m benchmarks.issues.report target/recorded-dev.jsonl
```

The replay reads the steps before the first unsupported command or edit and takes
up to three distinct plain `grep` arguments, discarding paths and flags. It never
runs a recorded command. The agent may have browsed the tree before choosing its
words, and searching the whole tree can differ from its scoped command.

All sampled Verified cases count. No usable argument means no candidates and a
miss. `tasks_with_probes` counts sessions with an accepted argument.
`given_probes` reports scores for those sessions when coverage is incomplete.
Keep the full denominator visible. A missing record is an error.

The manifest covers all 500 Verified tasks: 348 in development and 152 in test.
The balanced development sample has 63. Add `--sample remaining` to both `fetch`
and `agent` for the others, with `--transient --resume` on `agent`, then
concatenate the two outputs for a full report.

### Direct search with probes

Pass `--probes recorded` or `--probes suggested` to **run** to test terse queries.

```sh
python3 -m benchmarks.issues run --split dev --probes recorded \
  --binary target/release/rr --output target/keywords.jsonl \
  --reference target/before/rr target/keywords-before.jsonl
python3 -m benchmarks.issues.report target/keywords.jsonl --baseline target/keywords-before.jsonl
```

The ranker gets the first argument and, separately, all arguments joined by
spaces. Both search the whole tree, not just ripgrep's files. Both versions use
one set of arguments, taken from the candidate's selector or the archive. Sessions
without arguments must return nothing and count as misses. The timer excludes
probe selection and ripgrep.
