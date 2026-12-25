# Benchmarks

Run from the workspace root. `just bench check` installs the pinned Python
tools in `.tools/benchmarks`, then runs the tests and type checks.

```sh
just bench check
. .tools/benchmarks/bin/activate
cargo build --locked --release -p repo-reaper-cli --bin rr
```

## Time a search

Generate a corpus in a new directory. The optional third argument to
`just bench corpus` sets the seed. Use the same scale and seed to compare builds.

```sh
just bench corpus target/example medium
python3 -m benchmarks.timing.command target/release/rr -d target/example/tree 'order status job'
```

## Find files from issue descriptions

Compare the ranked files with the files changed by each fix. This example
uses Git, curl and ripgrep. Only `fetch` needs the network.

```sh
python3 -m benchmarks.issues fetch --split dev --repo gin-gonic/gin
python3 -m benchmarks.issues prepare --split dev --repo gin-gonic/gin
python3 -m benchmarks.issues run --split dev --repo gin-gonic/gin --output target/gin.jsonl
python3 -m benchmarks.issues.report target/gin.jsonl
```

Use the same selection for `fetch`, `prepare` and `run`. Omit `--repo` to include
every repository in the split. The default sample caps issues per repository.
Add `--sample all` to remove the cap. Tune on `dev` and reserve `test` for the
final evaluation.

Choose a new output file for each run. Use `--resume` to finish an interrupted run.
