//! Reproducible correctness checks and growth probes on generated inputs.

mod episode;
mod fixture;
mod search;
#[cfg(test)]
mod tests;
mod timing;

use std::{
    fs::{self, File},
    io::{self, Write},
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, ValueEnum};
use fixture::{Input, Pair};
use repo_reaper_core::config::Config;
use repo_reaper_workload::{
    SEED,
    synthetic::{MAX_BYTES, MIN_BYTES},
};
use rust_stemmers::{Algorithm, Stemmer};
use search::Run;
use serde_json::{Value, json};
use timing::Settings;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Suite {
    Ir,
    Agent,
    Both,
}

#[derive(Parser)]
#[command(about = "Check seeded search cases and report per-stage scaling as JSONL")]
struct Options {
    #[arg(long, default_value_t = SEED)]
    seed: u64,
    /// First case ID. Use with --cases 1 for a single case.
    #[arg(long, default_value_t = 0)]
    start: u64,
    #[arg(long, default_value_t = 64, value_parser = clap::value_parser!(u64).range(1..))]
    cases: u64,
    /// Start separate processes at distinct offsets with a common stride.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..))]
    stride: u64,
    #[arg(long, value_enum, default_value_t = Suite::Both)]
    suite: Suite,
    #[arg(long, default_value_t = 4096)]
    small: usize,
    #[arg(long, default_value_t = 16384)]
    large: usize,
    /// Number of alternating timed groups at each size. Must be odd.
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u8).range(3..=31))]
    samples: u8,
    /// Minimum normalized slowdown (2 means double per input byte).
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u32).range(2..))]
    factor: u32,
    #[arg(long, default_value_t = 100)]
    floor_us: u32,
    /// Also save any case where one stage exceeds this median. Zero disables it.
    #[arg(long, default_value_t = 10000)]
    slow_us: u64,
    #[arg(long, default_value_t = 10, value_parser = clap::value_parser!(u16).range(1..))]
    top_n: u16,
    /// Time complete builds, feedback expansion and single-file replacement.
    #[arg(long)]
    deep: bool,
    /// Exercise parsed and fallback field extraction instead of lexical indexing.
    #[arg(long)]
    fields: bool,
    /// Skip sampling and just run the differential and retrieval checks.
    #[arg(long)]
    check_only: bool,
    /// Replay a capture or a directory of captures in filename order.
    #[arg(long)]
    replay: Option<PathBuf>,
    /// Write failing or interesting pairs to this directory, keyed by input digest.
    #[arg(long, default_value = "target/perf-fuzz")]
    out: PathBuf,
    /// Save all inputs, including those below both thresholds.
    #[arg(long)]
    save_all: bool,
}

impl Pair {
    fn exercise(&self, opts: &Options, config: &Config) -> Result<(Value, bool)> {
        let [small, large] = &self.inputs;
        ensure!(
            self.version == 1 && self.k != 0,
            "unknown capture version or invalid result limit"
        );
        ensure!(
            (small.language.as_str(), small.kind.as_str())
                == (large.language.as_str(), large.kind.as_str()),
            "language or family changed with budget"
        );
        for input in &self.inputs {
            input.validate(self.agent)?;
        }
        let k = usize::from(self.k);
        let left = Run::prepare(small, config, self.mode, k)?;
        let right = Run::prepare(large, config, self.mode, k)?;
        let bytes = [left.bytes, right.bytes];
        let ranked = right.ranked.len();
        let matches = right.matches;
        let actions = if self.agent {
            episode::replay(&left, config, k)?;
            episode::replay(&right, config, k)?
        } else {
            Vec::new()
        };
        let settings = Settings {
            samples: opts.samples,
            factor: opts.factor,
            floor_us: opts.floor_us,
        };
        let literal_ranks = (!self.agent).then(|| right.literal_ranks());
        let deep = self.deep || opts.deep;
        let timings = if opts.check_only {
            Vec::new()
        } else {
            search::measure([left, right], config, self.mode, k, settings, deep)
        };
        let growth = timings
            .iter()
            .filter(|s| s.flagged)
            .map(|s| s.stage)
            .collect::<Vec<_>>();
        let slow = timings
            .iter()
            .filter(|s| opts.slow_us != 0 && s.large_ns / 1000 >= opts.slow_us)
            .map(|s| s.stage)
            .collect::<Vec<_>>();
        let flag = !growth.is_empty() || !slow.is_empty();
        let report = json!({
            "suite": if self.agent { "agent" } else { "ir" },
            "seed": self.seed, "id": self.id, "kind": large.kind, "language": large.language,
            "bytes": bytes, "files": large.files.len(), "query_bytes": large.query.len(),
            "pattern_bytes": large.regex.len(), "targets": large.targets.len(),
            "ranked": ranked, "regex_hits": matches, "mode": self.mode, "k": k,
            "deep": deep, "literal_ranks": literal_ranks, "actions": actions,
            "samples": opts.samples, "timings": timings, "factor": opts.factor,
            "floor_us": opts.floor_us, "slow_us": opts.slow_us,
            "growth": growth, "slow": slow,
        });
        Ok((report, flag))
    }
}

fn save(dir: &Path, data: &[u8], hash: &str) -> Result<PathBuf> {
    fs::create_dir_all(dir)?;
    let path = dir.join(format!("{hash}.json"));
    match File::create_new(&path) {
        Ok(mut f) => f.write_all(data)?,
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            ensure!(
                fs::read(&path)? == data,
                "different content already at {}",
                path.display()
            );
        }
        Err(e) => return Err(e.into()),
    }
    Ok(path)
}

fn check(opts: &Options, pair: &Pair, config: &Config, output: &mut impl Write) -> Result<bool> {
    let data = serde_json::to_vec(pair)?;
    let digest = blake3::hash(&data).to_hex().to_string();
    let result = catch_unwind(AssertUnwindSafe(|| pair.exercise(opts, config)));
    let (mut report, flag) = match result {
        Ok(Ok(summary)) => summary,
        err => {
            let path = save(&opts.out, &data, &digest)?;
            let message = format!(
                "seed {} case {} failed, replay with --replay {}",
                pair.seed,
                pair.id,
                path.display()
            );
            match err {
                Ok(Err(e)) => return Err(e.context(message)),
                _ => bail!("{message}"),
            }
        }
    };
    if flag || opts.save_all {
        report["capture"] = json!(save(&opts.out, &data, &digest)?);
    }
    report["digest"] = json!(digest);
    serde_json::to_writer(&mut *output, &report)?;
    writeln!(output)?;
    Ok(flag)
}

fn captures(path: &Path) -> Result<Vec<PathBuf>> {
    if !path.is_dir() {
        return Ok(vec![path.to_owned()]);
    }
    let mut files = Vec::new();
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        if entry.file_type()?.is_file() && entry.path().extension().is_some_and(|s| s == "json") {
            files.push(entry.path());
        }
    }
    ensure!(!files.is_empty(), "no captures in {}", path.display());
    files.sort_unstable();
    Ok(files)
}

fn config() -> Config {
    Config {
        n_grams: 1,
        stemmer: Stemmer::create(Algorithm::English),
        stop_words: stop_words::get(stop_words::LANGUAGE::English)
            .iter()
            .copied()
            .map(str::to_owned)
            .collect(),
    }
}

fn main() -> Result<()> {
    let opts = Options::parse();
    ensure!(opts.samples % 2 == 1, "--samples must be odd");
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global()?;
    let config = config();
    let mut output = io::BufWriter::new(io::stdout().lock());
    let start = Instant::now();
    let mut checked = 0u128;
    let mut flagged = 0u128;
    if let Some(path) = &opts.replay {
        for file in captures(path)? {
            let pair: Pair = serde_json::from_slice(&fs::read(&file)?)
                .with_context(|| format!("reading {}", file.display()))?;
            flagged += u128::from(check(&opts, &pair, &config, &mut output)?);
            checked += 1;
        }
    } else {
        ensure!(
            opts.small >= MIN_BYTES && opts.small < opts.large && opts.large <= MAX_BYTES,
            "expected {MIN_BYTES} <= small < large <= {MAX_BYTES}"
        );
        let ids = (opts.cases - 1)
            .checked_mul(opts.stride)
            .and_then(|n| opts.start.checked_add(n));
        ids.context("case ID overflow")?;
        let suites: &[bool] = match opts.suite {
            Suite::Ir => &[false],
            Suite::Agent => &[true],
            Suite::Both => &[false, true],
        };
        for offset in 0..opts.cases {
            let id = opts.start + offset * opts.stride;
            for &agent in suites {
                let pair = catch_unwind(|| Pair::generate(&opts, id, agent)).map_err(|_| {
                    let suite = if agent { "agent" } else { "ir" };
                    anyhow::anyhow!(
                        "generation failed with --suite {suite} --seed {} --start {id} \
                         --cases 1 --small {} --large {}",
                        opts.seed,
                        opts.small,
                        opts.large
                    )
                })?;
                flagged += u128::from(check(&opts, &pair, &config, &mut output)?);
                checked += 1;
            }
        }
    }
    output.flush()?;
    eprintln!(
        "{checked} pairs checked, {flagged} timing candidates in {:.3} s",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}
