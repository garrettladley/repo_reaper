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

Search a local repository by issue description, identifier, path or regex.

```sh
cargo build --release -p repo-reaper-cli --bin rr
target/release/rr 'where do we rank source files' crates
target/release/rr 'rank_with_explanations' crates -n 3 --json --explain
target/release/rr regex 'fn (rank|score)' crates
```

Ranked search returns up to one excerpt per file. The default limit is 10 files.
Use `-n`, `-t` or `--top-n` to change it. Use `--n-grams` for token width
with unfielded rankers. Omitting the query starts an interactive session.
Both `-d PATH` and a positional path can restrict a search to a file or
directory. Paths in ranked output are relative to the search root.

Each excerpt covers up to 21 lines or 4096 bytes. Adjust the line budget
with `--lines`. The scoring window spans a third of the line budget and maximizes weighted
distinct term coverage. Its midpoint sits a quarter of the way down the
excerpt when there is room, leaving more context for the code that follows.
Ties favor earlier text. An issue title containing a complete filename stem
can raise that file's score once. Path-only matches show the file header. `--files`
skips excerpt reads and prints the file scores. `--json` emits an array
with 1-based inclusive lines and 0-based, end-exclusive byte offsets.
The source slice preserves line endings. Empty files have no excerpt.
`--explain` adds the ranking breakdown to JSON. Search exits with 0 for
hits, 1 for no results and 2 for errors.

Use `rr --context-lines 210 --json "query" PATH` to share up to 210 lines
across the entire answer. This option replaces `--lines`. It reserves one
line per hit in rank order. Each hit gets three fifths of the extra lines
plus its equal share of the other two fifths, rounded up. Only lines in the
returned excerpt count. Short files and the 4096-byte cap can free lines
for later hits. If every excerpt fills its allowance, ten hits receive
129, 48, 18, 7, 3, 1, 1, 1, 1 and 1 lines. The scoring window is capped at seven.
Hits with no remaining line budget still return their paths and scores.

Regex output is ordered by path and byte offset. In text mode the CLI flushes
the first hit, then buffers subsequent writes. Both ranked and regex scans prefetch up
to two groups of 96 paths on a traversal thread for larger trees. Rayon
handles file processing. Use `RAYON_NUM_THREADS` to control its pool size.
Regex workers bound queued match ranges and group large files by byte size.
Above 6 MiB, the scanner uses 256 KiB reads for nonempty literals up to
that size and for expressions that match only within a line, consume at
least one byte and have no assertions. It validates the whole file as
UTF-8 before returning any hits. More than 2048 hits, over 256 KiB of
saved variable match text, or a line that exceeds the line buffer trigger
a rewind and whole-file scan. Other patterns can also need the full file.
Use the visitor API to avoid retaining the entire result set.
`rr regex --json PATTERN [PATH]` emits an array of exact matches. Paths
include the supplied root. Byte offsets form a half-open range. The
1-based line numbers identify the start and end cursors, so a match
ending in a newline has its end cursor on the next line.

## Repeated searches

Use `--batch` to search a fixed checkout several times. Send one JSON string
per line on stdin. The process writes and flushes one JSON array per query,
in input order, including `[]` on a miss. Escape newlines inside an issue.

```sh
printf '%s\n' '"find ranker"' '"error\nat src/main.rs:10"' | target/release/rr --batch -d crates
printf '%s\n' '"fn rank"' '"struct (Query|Term)"' | target/release/rr regex --batch -d crates
```

Use `regex --batch` for regular expressions. The first scan records a
compact filter of three- and six-byte sequences for each file read in full.
Large streamed files without filters remain candidates on later requests.
Later requests use the trigram plan and, where possible, a required literal
to skip impossible files. The regex engine verifies every candidate.
The output matches single-pattern JSON searches. Each filter uses 16 bytes
to 8 KiB plus path and bookkeeping. Collisions and unrestricted patterns
can cause extra reads. The source tree must remain unchanged.
An invalid pattern terminates the batch with exit 2.

Use `--files` to skip excerpt reads or `--explain` to include score details.
The index is prepared once, on the first valid request. Excerpts are read
from disk. Restart after source edits. A successful batch exits 0 even if
every query misses. An invalid record or a record over 1 MiB including the
line terminator stops processing with exit 2 and reports the line number.

## Ranking

The default `code` ranker combines filename, path, identifier, symbol, comment
and content matches. An explicit path or a request for tests or documentation
changes how it weights those files.

In a multi-line issue the heading and inline code carry more weight.
The first nonempty line usually supplies the heading. The ranker looks
past introductory lines ending in a colon, simple opening tags and
one-word Markdown headings when another line follows. Those words
remain searchable. For example, in `Details:\nCache refresh fails`,
`Cache refresh fails` supplies the heading.

Long reports pasted on one line can still contain a Markdown heading,
code fence or HTML comment. With at least 24 words and a marker after
two or more words, the ranker uses the text before the marker as the
heading. If the marker follows more than 24 words, only the first 12
form the heading. Fully quoted searches keep their literal meaning.

A symbol mentioned just once in the heading gets a smaller boost than
a repeated name. For backticked terms unique to the body, the ranker
scales the usual inline code weight by inverse document frequency
divided by three, bounded between
half and double. These adjustments leave excerpt scoring unchanged. Each issue term
also gets a small bonus if it occurs in the first 32 content tokens of a
file. Partial input from `--stdin` omits that bonus because the beginning
of the file may be missing. Stack traces use
path suffixes, so a checkout prefix can differ. A trace mentioning a test
preserves its role weighting. A direct path query can target a dotfile
such as `.env` or a specific line such as `.env:20`. The default source
preference treats dotfiles and common settings formats as configuration.
It also downweights versioned bundles such as `static/widget-3.1.js`
as likely third-party code. These are filename heuristics.

For a plain, single-line search with two or three distinct words, long
files incur a smaller length penalty and individual identifiers get a
smaller boost. A declaration search such as `class Widget` also doubles
the symbol field weight. Queries with a recognized path, quoted phrase
or backticked name retain the usual weights.

When searching full files for a compound name, a matching content token earns
extra credit over files matching only its parts. A single double-quoted
phrase earns the same credit for adjacent content tokens. Both are soft
preferences over normalized tokens. Partial matches remain available and
punctuation or case may differ. Use `rr regex` for exact spelling.
The credit counts once per file, equivalent to one saturated content field
and one filename match per original query term. The score breakdown puts
it in the name's content contribution or the phrase's positional bonus.

Excerpt selection gives more relative weight to reproduction details in
the body. Each stage keeps at most 128 matching terms by weighted
inverse document frequency and uses a stable path tie-breaker. Quoted phrases
in single-line searches get a bounded proximity bonus. For other searches
the two strongest eligible heading words can boost the score by up to 25%
when they appear within eight content positions. This needs at least one
rare word (in at most one file or one eighth of files, whichever is larger).
It never joins terms from separate input fragments. With `--stdin` only
explicit phrases get a bonus because the supplied lines already center
on matches.

For a small result limit, the ranker keeps the best files in a heap.
Once the heap is full, a candidate can be dropped before reading its
metadata if its maximum possible score falls below the lowest retained
score. A tie still needs a path comparison. Single-term lookups that
score each file only once skip the per-document score table.

The default ranker uses lexical hints for declarations, imports, comments
and strings across file types. Hints can miss unusual syntax or misclassify
text. Every source token is still indexed independently of those hints.
`rr -r bm25-proximity` and `rr -r bm25f` use syntax captures where a parser
is available. Changing the analysis mode invalidates a cached snapshot.
To build a smaller CLI without bundled parsers, use
`cargo build --release -p repo-reaper-cli --bin rr --no-default-features`.
The default code search still uses the same lexical hints. Parser-backed
rankers then use the fallback extractor for every file.
Files with unfamiliar extensions retain exact terms and identifier
components without requiring a parser. Fielded ranking keeps literal code and
prose terms. Unfielded ranking stems prose. Words can include Unicode identifier
characters and hyphens. Matching uses lowercase spelling. Case and digit splits
use ASCII transitions, and underscores and hyphens split components in any script.
Canonical Unicode equivalents with different spellings can still differ.

See [the measured results](benchmarks/RESULTS.md) for retrieval quality,
latency, peak memory and known regressions. The [benchmark protocol](benchmarks/README.md)
explains how to reproduce the issue and generated workloads.

## Tracing

Build the CLI with `cargo build --release --bin rr --features tracing`. The
default build has no tracing dependency. With this feature, `--trace` or
`RR_TRACE=info` writes phase durations and counts to stderr. Use
`RR_TRACE=debug` for document reads and parsing, and `RR_TRACE=trace` for
tokenization. The latter two can produce many events. The `ranked files`
event reports the number of candidates offered to selection, how many
were pruned by a score bound and how many were returned. The spans omit
the query, file paths and source text. Report uninstrumented timings separately.

```sh
RAYON_NUM_THREADS=3 target/release/rr --trace -d crates 'where are terms ranked'
```

Libraries expose the same `tracing` feature. The application installs the
subscriber. The verified inner loops have no instrumentation.

## Correctness

An index lookup must preserve every file the regex matches. Ranked search
must return the same ordered prefix as sorting all candidates with their
full scores. The checks below exercise these and related invariants.

| Level | Where | Run |
| --- | --- | --- |
| Unit | next to the code | `just test` |
| Property (quickcheck) | `crates/regex-plan/tests/property.rs`, `crates/regex-search/tests` | `just test` |
| Hypothesis (Hegel) | `crates/regex-plan/tests/hypothesis.rs`, `crates/ranking/tests/selection.rs` | `just test` |
| Fuzz (libFuzzer) | `fuzz` | `just fuzz plan_soundness 60` or `just fuzz ranked_files 60` |
| Proof (Verus, Lean) | `verification` | `just verify` and `just verify-mutants` |

Verus verifies the Rust kernels for planning and search against their
specifications. Aeneas translates the posting merges into Lean. Verification
regenerates that translation and checks the proofs against it. Additional
Lean models cover properties such as phrase alignment, heap selection
and score bounds over rational numbers. Differential tests exercise the
connections to the Rust implementation, including regex translation,
metadata lookup, floating-point scores and path ties. The proofs cover
specific kernels and models. Retrieval quality is measured empirically.

## Local indexes

Use `rr --index-dir .rr "query"` to reuse a ranked index across runs.
The directory is excluded from the indexed tree. The cache compares the
current visible paths and file contents on each invocation, including changes
to ignore rules. Use `--reindex` to force a rebuild. Changed files retire old
postings in one batch. Extensive changes switch to the streaming builder.
The writer encodes term lists in parallel with up to twelve 128 KiB
buffers. A list that cannot fit uses a separate serial buffer. The catalog
is streamed. Temporary files are renamed over a single checksummed snapshot. Concurrent
edits can still race a scan, so consistent measurements require a stable tree.

One-shot and batch searches read only the requested term blocks when the
ranker supports it. A sorted directory locates dictionary pages of at most
128 terms. Readers check each requested page and posting list on first use.
Damage in an unrelated page can go undetected until it is needed.
Small edits also apply in memory, up to 256 changed
or removed files and 512 KiB of changed text. For smaller repositories
the scanner caps new or modified files at one eighth of the previous file
count, with a minimum of eight. Small edits leave the base snapshot
intact. Each new process rechecks the files and analyzes any edits again.
Larger changes, full loads and `--reindex` refresh the snapshot.
Each batch keeps the decoded blocks and its original open snapshot until
exit. Memory can grow with the number of distinct terms. Cosine norms,
query likelihood, feedback and interactive search require the complete index.
Interactive search coalesces file events and reconciles on the next query. Query logging is opt-in with
`--query-log PATH`. Keep logs outside the corpus.

### Fixed checkouts

For repeated commands on a fixed checkout, save a snapshot and open it
with `--frozen-index`. This mode skips the source walk and never rebuilds.

```sh
rr --index-dir .rr --reindex 'order status' src
rr --index-dir .rr --frozen-index --json 'lookup job' src
```

Rankings describe the **last saved snapshot**. They ignore later edits,
additions, removals, ignore-rule changes and any temporary in-memory edits
from another search. Use `--reindex` to save a new snapshot. The usual
search without `--frozen-index` still checks the current files.

Use this option with a ranked query or `--batch`. A missing or incompatible
snapshot or a damaged requested block is an error. `--files` needs no source
reads. For excerpts, the CLI compares the displayed files to their stored
content hashes and fails if the bytes differ. JSON output buffers one
answer until every requested excerpt passes. Changes elsewhere can still
make the ranking stale.

## Rank ripgrep results

To choose starting points from an issue, run
`target/release/rr --suggest --json -n3 -- 'Handle readPacket errors in parse_header'`.
This reads only the text you supply. It favors title mentions and code-like
names, breaking ties by first appearance. The result is an array of literal
strings. Pass each as a separate `rg -F -e` argument. With plain output there
is one suggestion per line. Exit status 1 means there were no suggestions.

```sh
rg --json -C 3 -F 'doc_freq' crates | target/release/rr --stdin --json 'weight rare terms' crates
rg -l -0 -F -e 'doc_freq' -e 'idf' crates | target/release/rr --paths0 --json 'weight rare terms' crates
target/release/rr --rg-json matches.jsonl 'weight rare terms' crates
```

Use `--paths0` to rank whole files selected by another tool. This can save
considerable pipe traffic for broad searches and find context outside the
matching lines. It reads each distinct file in full. Send UTF-8 paths of up
to 64 KiB, each ending in NUL, including the last one. Empty input is a
valid empty result. Paths are relative to the working directory or absolute.
Explicit files may be ignored by the normal walker. Each must resolve to a
regular text file in scope, outside any nested `.git` directory. Any invalid
record or unreadable source fails the search. The selection is temporary.

Use `--stdin` to rank only the supplied lines, without walking the tree.
Multiple ripgrep streams can be concatenated. Matching and neighboring
context lines contribute lexical and path evidence per file. Disconnected
regions have an eight-position gap in the content field. Phrases, proximity
bonuses and n-grams cannot cross the gap. Partial files skip syntax extraction
and header heuristics. The displayed excerpt
comes from one contiguous verified region. Duplicate lines are counted
once. An isolated region containing only context is discarded.
`--rg-json FILE` (or `-` for stdin) searches the regular corpus too, adds
otherwise excluded candidates for this invocation and prefers supplied
regions with query evidence. The extra candidates stay out of the cache.

Run both commands from the same working directory. The input paths must
resolve within the selected scope and match the current UTF-8 source,
including line endings. For files with a byte order mark, use
`rg --encoding none` to preserve raw offsets. Use a stable source tree
during the search. Recreate the input after edits.

## Working set for a single query

For fielded searches with a known query and no feedback, the one-shot
builder only creates postings for the analyzed terms and phrase components.
It still processes every visible file and counts every token, preserving
document lengths, field positions and frequency statistics used by the
ranker. Evaluation shares a projection across its known queries. Supplying
a filter to `InvertedIndex::with_terms` produces a partial vocabulary unsuitable for
corpus statistics, feedback, cosine norms or a persistent full index.

On Linux and macOS, a small redirected file or a closed pipe can share
one projection across an uncached fielded batch. All records must fit in
the first read (up to 8 KiB and 128 newline-terminated queries). An
interactive batch never waits for the writer to close. It keeps the full
vocabulary for future requests, as do larger batches. Feedback always
requires the full vocabulary.

Rust callers can read a posting's counts with `TermDocument::length()` and
`TermDocument::term_freq()`. These accessors replace the public fields.
Both return `usize`. The in-memory representation stores common counts in
32 bits and keeps wider counts out of line.

`DocumentMetadata::field_lengths` and `DocumentMetadataUpdate::field_lengths`
use `FieldLengths`. Pass `Default::default()` for an empty table or convert
a `HashMap<DocumentField, usize>` with `.into()`. Use `.get(field)` to
distinguish an absent field from an explicit zero. The serialized map
format is unchanged.

Position lists can store two 16-bit values per word. `PositionSlice::gap_count()`
and `iter_gaps()` read both representations without allocating. `gaps()` now
returns `Cow<'_, [u32]>` and expands paired values on demand. Recreate library
snapshots for schema 12. The CLI automatically rebuilds older ranked caches.
