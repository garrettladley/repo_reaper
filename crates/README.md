# Crates

Each crate owns one concern. Dependencies point down this page. `ranking`
needs only the `reader` interface, so it builds alongside `index`, and an
edit to one does not recompile the other.

## Applications

- `cli`: the `rr` command
- `core`: re-exports for library users, with the Criterion benchmarks
- `workload`: seeded source trees and queries for tests and benchmarks

## Search

- `engine`: thread-safe search over a live index
- `cache`: selectively loaded ranked snapshots behind `--index-dir`
- `evaluation`: datasets, metrics and feature export
- `passages`: source windows for ranked files
- `ranking`: scoring algorithms and explanations
- `regex-search`: regex search over trigram and sparse n-gram indexes
- `rg-input`: checked ripgrep output

## Index

- `event-log`: file changes replayed into an index
- `inverted-file`: compressed frequency-only export
- `snapshot`: versioned JSON snapshots
- `index`: the in-memory fielded index
- `reader`: what a ranker may ask of an index
- `postings`: compact postings and document-ordered lists
- `corpus`: the documents that belong in an index

## Text

- `query`: query analysis and expansion
- `code-intelligence`: features extracted from source code
- `documents`: document registry, metadata and quality signals
- `tokenizer`: tokenizers and field analyzers
- `regex-plan`: lowers regex syntax into the trigram planner
- `fs-walk`: gitignore-aware file walking
- `types`: types shared by the crates above

## Verified kernels

These have no dependency on another crate here. `verification` holds their
proof scripts.

- `plan-kernel`: regex shapes to trigram plans (Verus)
- `position-kernel`: position lists, packed encodings and windows (Verus)
- `postings-kernel`: sorted posting-list set operations (Aeneas and Lean)
- `search-kernel`: sorted rows, masks and bounded vocabularies (Verus)
- `text-kernel`: scanners for lines, words, literals and records (Verus)
