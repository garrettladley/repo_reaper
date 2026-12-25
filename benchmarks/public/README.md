# Public query sets

Adapters for local copies of CoSQA and RepoQA. Start with the
[setup](../README.md#quick-start), put the inputs in `target/public` and use new
output directories. Keep labels, predictions and receipts out of the searched trees.

## CoSQA

Download the code map and development split from the
[pinned retrieval data](https://github.com/Jun-jie-Huang/CoCLR/tree/14ebcacf9e9bc3e7109102632bc63047876f27d2/data/search).
The 500 questions share 6,267 snippets.

```sh
python3 -m benchmarks.public.cosqa prepare target/public/code_idx_map.txt \
  target/public/cosqa-retrieval-dev-500.json target/cosqa --split dev
python3 -m benchmarks.public.search cosqa target/cosqa > target/snippets.jsonl
python3 -m benchmarks.public.cosqa score target/cosqa target/snippets.jsonl
```

Filenames follow SHA-256 order by default, independently of the labels. Other names
can change path matches and tie breaks, so keep each run's receipt. The scorer
counts distinct paths in first-seen order, checks the prepared snippets and refuses
missing or duplicate IDs. Predictions from another tool need one row per question,
with an explicit `error` or `timeout` for a failed query.

## RepoQA

Download the compressed [June 23, 2024 release](https://github.com/evalplus/repoqa_release/releases/tag/2024-06-23).
Scoring needs a locally cached `o200k_base` vocabulary for `tiktoken`.
This checks one development question.

```sh
printf '%s\n' '["python-psf__black-00"]' > target/selection.json
python3 -m benchmarks.public.repoqa prepare target/public/repoqa.json.gz target/repoqa \
  --ids target/selection.json > target/questions.jsonl
python3 -m benchmarks.public.search repoqa target/questions.jsonl > target/passages.jsonl
python3 -m benchmarks.public.repoqa score target/repoqa target/passages.jsonl \
  --ids target/selection.json > target/coverage.jsonl
```

Each question searches its own repository. Preparation writes every snapshot but
emits only the selected requests. The scorer checks the first 50 passages against
the source, ranks distinct paths and charges each file line once. A line over the
remaining budget ends the prefix. All target lines count, including blank ones.
Missing and failed queries are misses. File rank and full coverage at 8,000 tokens
are separate measures.

The [Lean model](../../verification/aeneas/PostingsKernel/Discovery.lean) checks the
prefix cutoff for given line costs. Tests cover tokenization, file checks and
coordinate conversion.
