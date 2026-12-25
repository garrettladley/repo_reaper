# Benchmarks

Local checks of retrieval quality, latency and memory. See the
[results on 182 held-out issues](RESULTS.md) for measurements and known
regressions.

## Quick start

Run everything from the workspace root. The tools support Python 3.9 and later.
This installs the pinned [requirements](requirements.txt) in `.tools/benchmarks`,
then runs the unit tests and strict type checks:

```sh
just bench-check
```

For the commands below, activate that environment, limit the search threads and
build the binary.

```sh
. .tools/benchmarks/bin/activate
export PYTHONDONTWRITEBYTECODE=1 RAYON_NUM_THREADS=3
cargo build --locked --release -p repo-reaper-cli --bin rr
```

Time searches on generated files, with no download:

```sh
just corpus target/example medium 1592642302
python3 -m benchmarks.timing.command --runs 7 target/release/rr \
  -d target/example/tree 'order status job'
```

Measure issue retrieval on one project. This also needs Git, curl and
[ripgrep](https://github.com/BurntSushi/ripgrep). Only `fetch` uses the network.

```sh
python3 -m benchmarks.issues fetch --split dev --repo gin-gonic/gin
python3 -m benchmarks.issues prepare --split dev --repo gin-gonic/gin
python3 -m benchmarks.issues run --split dev --repo gin-gonic/gin --output target/gin.jsonl
python3 -m benchmarks.issues.report target/gin.jsonl
```

Drop `--repo` for the full development sample, which uses several GiB under
`target/swe`. Every command accepts `--help`.

## Directory guide

| Directory | Contents |
| --- | --- |
| [`issues`](issues/README.md) | File and excerpt retrieval on real issues, agent sessions and paired reports |
| [`timing`](timing/README.md) | Latency, CPU time, memory, caches and profile-guided builds |
| [`generated`](generated/README.md) | Seeded search and replay, and exact lookups on mixed source |
| [`public`](public/README.md) | CoSQA and RepoQA adapters |
| `common` | Shared hashing, typed JSON, metrics and process timing |
| `tests` | Unit tests for all of the above |

## Ground rules

- Tune on `--split dev`. Reserve `--split test` for evaluating a fixed design.
- Compare binaries on the same inputs and in the same run. Host load and
  filesystem caches change between runs.
- Target repositories are data. The tools never run their code, builds or tests.
- Keep datasets, runs and rendered reports in `target` or `.tools`. Both are ignored.
