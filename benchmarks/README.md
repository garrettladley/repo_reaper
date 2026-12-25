# Benchmarks

Run from the workspace root. `just bench check` installs the pinned tools in
`.tools/benchmarks`, then runs the tests and type checks.

```sh
just bench check
. .tools/benchmarks/bin/activate
cargo build --locked --release -p repo-reaper-cli --bin rr
```

Time a search on generated files:

```sh
just bench corpus target/example medium
python3 -m benchmarks.timing.command target/release/rr -d target/example/tree 'order status job'
```

Measure retrieval on real issues. This needs Git, curl and ripgrep, and only
`fetch` uses the network. Drop `--repo` for the full sample.

```sh
for step in fetch prepare run; do
  python3 -m benchmarks.issues $step --split dev --repo gin-gonic/gin --output target/gin.jsonl
done
python3 -m benchmarks.issues.report target/gin.jsonl
```

Tune on `dev` and keep `test` for a finished design. The other benchmark commands
also take `--help`. Results depend on the commit and machine, so do not commit them.
