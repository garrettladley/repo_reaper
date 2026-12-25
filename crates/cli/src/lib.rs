//! The `rr` command line: ranked and regex search over a directory.
//!
//! The crate is one program behind two binaries, `rr` and `repo-reaper-cli`, which both call [`main`].
//! It has no search API of its own. To search from Rust, use the workspace crates it is built from.
//!
//! The arguments select what runs. A query prints one ranked excerpt per file, `regex PATTERN` prints
//! every match, and no query starts an interactive session. `rr --help` lists the other modes.
//!
//! Results go to stdout and errors to stderr. In JSON output, `start` and `end` are 1-based inclusive
//! lines, and byte offsets are 0-based and end-exclusive. Ranked paths are relative to the searched
//! directory. Regex paths start with that directory as it was given, or `./` by default.
//!
//! # Examples
//!
//! The commands read the process arguments, so this example starts itself again with the arguments
//! `rr` would be given. The second process runs the search.
//!
//! ```standalone_crate
//! use std::{env, fs, process::{Command, ExitCode}};
//!
//! fn main() -> ExitCode {
//!     if env::args_os().len() > 1 {
//!         return repo_reaper_cli::main();
//!     }
//!     let dir = tempfile::tempdir().unwrap();
//!     fs::write(dir.path().join("retry.rs"), "// Notes\nfn retry_request() {}\n").unwrap();
//!     fs::write(dir.path().join("parse.rs"), "fn parse_header() {}\n").unwrap();
//!     let rr = |args: &[&str]| {
//!         Command::new(env::current_exe().unwrap())
//!             .current_dir(dir.path())
//!             .args(args)
//!             .output()
//!             .unwrap()
//!     };
//!
//!     // rr --json --lines 1 'retry request'
//!     let found = rr(&["--json", "--lines", "1", "retry request"]);
//!     assert_eq!(found.status.code(), Some(0));
//!     let hits: serde_json::Value = serde_json::from_slice(&found.stdout).unwrap();
//!     assert_eq!(hits.as_array().unwrap().len(), 1);
//!     assert_eq!(hits[0]["path"], "retry.rs");
//!     assert_eq!(hits[0]["start"], 2);
//!     assert_eq!(hits[0]["content"], "fn retry_request() {}\n");
//!
//!     // No file mentions the query, so the exit code is 1.
//!     let missing = rr(&["--json", "websocket"]);
//!     assert_eq!(missing.status.code(), Some(1));
//!     assert_eq!(missing.stdout, b"[]\n");
//!     ExitCode::SUCCESS
//! }
//! ```

use std::{
    collections::HashSet,
    io::{self, BufWriter, IsTerminal, Write},
    path::{Path, PathBuf},
    process::ExitCode,
    sync::Arc,
};

use anyhow::Result;
use clap::{Parser, Subcommand};
use eval::{EvalOutputFormat, evaluate};
use repo_reaper_index::{CorpusStats, InvertedIndex};
use repo_reaper_ranking::RankingAlgo;
use repo_reaper_tokenizer::{Config as ReaperConfig, n_gram_transform};
use rust_stemmers::{Algorithm, Stemmer};

mod batch;
mod color;
mod eval;
mod grep;
mod live_search;
mod ranked;
mod regex;
mod root;

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
#[command(group(clap::ArgGroup::new("ranked").args(["query", "batch"])))]
#[command(group(clap::ArgGroup::new("excerpts").multiple(true).args(["query", "batch", "eval_passages"])))]
#[command(group(clap::ArgGroup::new("json_output").multiple(true).args(["json", "batch"])))]
struct Args {
    /// Emit phase durations and counts to stderr
    #[cfg(feature = "tracing")]
    #[arg(long, global = true)]
    trace: bool,
    /// Directory or file to search (also accepts a positional PATH)
    #[clap(short, long, default_value = ".", global = true)]
    directory: PathBuf,
    /// Token n-gram width for unfielded rankers
    #[arg(long, default_value = "1", value_parser = positive)]
    n_grams: usize,
    /// Ranker (code, bm25-proximity, bm25f, bm25, cosim, ql, ql-jm, tfidf)
    #[clap(short, long, default_value = "code")]
    ranking_algorithm: RankingAlgo,
    /// Number of results to return
    #[arg(short = 'n', visible_short_alias = 't', long, default_value = "10", value_parser = positive)]
    top_n: usize,
    /// Print an array of hits with root-relative paths and exact source ranges
    #[arg(long, requires = "ranked")]
    json: bool,
    /// Color ranked text: auto colors a terminal unless NO_COLOR is set
    #[arg(long, value_name = "WHEN", default_value_t = clap::ColorChoice::Auto)]
    color: clap::ColorChoice,
    /// Palette for colored text (see --list-themes)
    #[arg(long, env = "RR_THEME", value_name = "NAME", default_value = "ansi", value_parser = color::theme::parse)]
    theme: &'static color::theme::Theme,
    /// List the themes, with a sample hit in each when output is colored
    #[arg(long, conflicts_with_all = ["query", "batch", "evaluate", "stats"])]
    list_themes: bool,
    /// Read JSON string queries on stdin and emit one JSON array per line using a fixed index
    #[arg(long, conflicts_with_all = ["evaluate", "stats", "stdin", "rg_json", "query_log"])]
    batch: bool,
    /// Suggest fixed search strings from an issue without opening the repository
    #[arg(long, requires = "query", conflicts_with_all = ["files", "explain", "rg_json", "stdin", "index_dir", "path", "query_log"])]
    suggest: bool,
    /// Include per-term, field, positional and quality scores in JSON
    #[arg(long, requires = "json_output")]
    explain: bool,
    /// Return paths and scores without reading source excerpts
    #[arg(long, requires = "ranked")]
    files: bool,
    /// Rank only validated ripgrep --json matches and context from stdin
    #[arg(long, requires = "query", conflicts_with_all = ["rg_json", "index_dir"])]
    stdin: bool,
    /// Rank whole files named on stdin, separated and terminated by NUL (rg -l -0)
    #[arg(long, requires = "query", conflicts_with_all = ["stdin", "rg_json", "suggest", "batch", "index_dir"])]
    paths0: bool,
    /// Augment directory results with ripgrep --json input from FILE or -
    #[arg(long, requires = "query", value_name = "FILE")]
    rg_json: Option<PathBuf>,
    /// Maximum source lines per hit, also bounded to 4096 bytes
    #[arg(long, default_value_t = repo_reaper_passages::DEFAULT_LINES, value_parser = positive, conflicts_with = "files")]
    lines: usize,
    /// Share a total line budget across hits, favoring earlier ranks (4096 bytes per hit)
    #[arg(long, requires = "excerpts", conflicts_with_all = ["lines", "files", "suggest"], value_parser = positive)]
    context_lines: Option<usize>,
    /// Score retrieval against the judgments in --eval-data
    #[arg(short, long, requires = "eval_data")]
    evaluate: bool,
    /// Evaluation output format
    #[clap(long, value_enum, default_value = "pretty")]
    eval_format: EvalOutputFormat,
    /// Add predicted source ranges in query and rank order to JSON evaluation
    #[arg(long, requires = "evaluate", conflicts_with = "eval_compare")]
    eval_passages: bool,
    /// Compare the current evaluation report against a saved JSON baseline
    #[clap(long)]
    eval_compare: Option<PathBuf>,
    /// Allowed negative delta before eval comparison fails
    #[clap(long, default_value = "0")]
    eval_regression_threshold: f64,
    /// JSON file defining the corpus, queries and expected results
    #[arg(long, requires = "evaluate", value_name = "FILE")]
    eval_data: Option<PathBuf>,
    /// Directory used for a cloned Git evaluation corpus
    #[arg(long, default_value = "target/eval/repo")]
    eval_workdir: PathBuf,
    /// Delete and reclone --eval-workdir for a Git corpus
    #[clap(long, default_value = "false")]
    fresh: bool,
    /// Print corpus statistics for the indexed directory and exit
    #[clap(long, default_value = "false")]
    stats: bool,
    /// Enable controlled abbreviation query expansion
    #[clap(long, default_value = "false")]
    query_expansion: bool,
    /// Enable experimental pseudo-relevance feedback expansion
    #[clap(long, default_value = "false")]
    feedback_expansion: bool,
    /// Write ranking feature export JSONL while evaluating
    #[clap(long)]
    export_features: Option<PathBuf>,
    /// Append interactive queries and rankings to a JSONL file
    #[arg(long)]
    query_log: Option<PathBuf>,
    /// Directory for a persistent ranked index
    #[arg(long, visible_alias = "cache-dir")]
    index_dir: Option<PathBuf>,
    /// Disable the persistent ranked index (the default without --index-dir)
    #[arg(long, conflicts_with_all = ["index_dir", "reindex"])]
    no_cache: bool,
    /// Rebuild the ranked index even when a compatible snapshot exists
    #[arg(long, visible_alias = "refresh-cache", requires = "index_dir")]
    reindex: bool,
    /// Use the last saved index without scanning for edits. Requires a fixed checkout
    #[arg(long, requires_all = ["index_dir", "ranked"], conflicts_with_all = ["reindex", "rg_json", "no_cache"])]
    frozen_index: bool,
    /// Respect Git ignore rules when indexing inside a Git repository
    #[clap(long, default_value_t = true, action = clap::ArgAction::Set)]
    respect_gitignore: bool,
    /// Ranked search query to run once, then exit
    #[arg(value_name = "QUERY", conflicts_with_all = ["evaluate", "stats"])]
    query: Option<String>,
    /// Restrict a ranked query to this directory or file
    #[arg(value_name = "PATH", requires = "query", conflicts_with = "directory")]
    path: Option<PathBuf>,
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Search files with a regular expression and exact verification
    Regex {
        /// Regex pattern to search for
        #[arg(required_unless_present = "batch", conflicts_with = "batch")]
        pattern: Option<String>,
        /// Print JSON with exact byte and line ranges for each match
        #[arg(long)]
        json: bool,
        /// Read JSON string patterns from stdin and return one array per pattern
        #[arg(long)]
        batch: bool,
        /// Restrict the regular expression to this directory or file
        #[arg(
            value_name = "PATH",
            requires = "pattern",
            conflicts_with = "directory"
        )]
        path: Option<PathBuf>,
    },
}

#[derive(Debug, PartialEq, Eq)]
enum CliMode<'a> {
    Regex { pattern: &'a str, json: bool },
    RegexBatch,
    Evaluate { data: &'a Path },
    Stats,
    Batch,
    ListThemes,
    Suggest { issue: &'a str },
    RankedOneShot { query: &'a str },
    Live,
}

fn positive(text: &str) -> Result<usize, String> {
    text.parse::<std::num::NonZeroUsize>()
        .map(std::num::NonZeroUsize::get)
        .map_err(|_| "expected a positive integer".to_string())
}

impl Args {
    fn line_budget(&self, hits: usize) -> repo_reaper_passages::LineBudget {
        repo_reaper_passages::LineBudget::new(self.lines, self.context_lines, hits)
    }

    fn root(&self) -> &Path {
        match self.command.as_ref() {
            Some(Commands::Regex {
                path: Some(path), ..
            }) => path,
            _ => self.path.as_deref().unwrap_or(&self.directory),
        }
    }

    fn mode(&self) -> CliMode<'_> {
        if let Some(Commands::Regex { pattern, json, .. }) = &self.command {
            return match pattern {
                Some(pattern) => CliMode::Regex {
                    pattern,
                    json: *json,
                },
                None => CliMode::RegexBatch,
            };
        }

        if self.list_themes {
            return CliMode::ListThemes;
        }

        if let Some(data) = self.eval_data.as_deref() {
            return CliMode::Evaluate { data };
        }

        if self.stats {
            return CliMode::Stats;
        }

        if self.batch {
            return CliMode::Batch;
        }

        if let Some(query) = &self.query {
            if self.suggest {
                return CliMode::Suggest { issue: query };
            }
            return CliMode::RankedOneShot { query };
        }

        CliMode::Live
    }
}

#[cfg(feature = "tracing")]
fn init_tracing(requested: bool) -> Result<()> {
    use tracing_subscriber::fmt::format::FmtSpan;
    let level = match std::env::var("RR_TRACE").as_deref() {
        Ok("trace") => tracing::Level::TRACE,
        Ok("debug") => tracing::Level::DEBUG,
        Ok("info" | "1" | "true") => tracing::Level::INFO,
        _ if requested => tracing::Level::INFO,
        _ => return Ok(()),
    };
    tracing_subscriber::fmt()
        .with_max_level(level)
        .with_span_events(FmtSpan::CLOSE)
        .with_writer(io::stderr)
        .try_init()
        .map_err(|err| anyhow::anyhow!("failed to enable tracing: {err}"))
}

/// Runs the command given by the process arguments and returns its exit code.
///
/// A single search returns 0 for hits, 1 for no results and 2 for errors, which it prints to stderr.
/// `--batch`, `--stats`, `--evaluate` and interactive sessions return 0 when they finish, even if
/// nothing matched. A search root that is missing or cannot be read is an error in all of them, not an
/// empty result. `--batch` reports it at the first request. Every mode also returns 0 if stdout is
/// closed before it finishes printing, as in `rr regex fn | head -1`. Regressions found by
/// `--eval-compare` are still errors.
///
/// Invalid arguments, `--help` and `--version` end the process here instead of returning. The codes
/// are 2 for invalid arguments and 0 for the other two.
///
/// # Examples
///
/// Forward to it from a binary's own `main`. This one starts itself again to see the exit codes.
///
/// ```standalone_crate
/// use std::{env, process::{Command, ExitCode}};
///
/// fn main() -> ExitCode {
///     if env::args_os().len() > 1 {
///         return repo_reaper_cli::main();
///     }
///     let rr = |args: &[&str]| {
///         Command::new(env::current_exe().unwrap()).args(args).output().unwrap()
///     };
///
///     // --suggest picks search strings from an issue without reading any files.
///     let found = rr(&["--suggest", "Handle readPacket errors in parse_header", "-n2"]);
///     assert_eq!(found.status.code(), Some(0));
///     assert_eq!(found.stdout, b"parse_header\nreadPacket\n");
///
///     assert_eq!(rr(&["--suggest", "1 2 3"]).status.code(), Some(1));
///
///     let invalid = rr(&["regex", "("]);
///     assert_eq!(invalid.status.code(), Some(2));
///     assert!(invalid.stderr.starts_with(b"rr: "));
///     ExitCode::SUCCESS
/// }
/// ```
pub fn main() -> ExitCode {
    match run_cli() {
        Ok(exit) => exit,
        Err(e)
            if e.chain().any(|cause| {
                cause
                    .downcast_ref::<io::Error>()
                    .is_some_and(|err| err.kind() == io::ErrorKind::BrokenPipe)
                    || cause
                        .downcast_ref::<serde_json::Error>()
                        .is_some_and(|err| err.io_error_kind() == Some(io::ErrorKind::BrokenPipe))
            }) =>
        {
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("rr: {e:#}");
            ExitCode::from(2)
        }
    }
}

/// Runs the command like [`main`], but returns errors instead of printing them.
///
/// The code is the one [`main`] would return, 0 or 1. Errors include stdout being closed early,
/// which [`main`] treats as success. Returning an error from a binary's own `main` makes it exit with
/// 1, the code for no results.
///
/// Invalid arguments, `--help` and `--version` still end the process, as in [`main`].
///
/// # Examples
///
/// This program chooses its own error message and exit code. It starts itself again to check them.
///
/// ```standalone_crate
/// use std::{env, fs, process::{Command, ExitCode}};
///
/// fn main() -> ExitCode {
///     if env::args_os().len() > 1 {
///         return repo_reaper_cli::run_cli().unwrap_or_else(|_| {
///             eprintln!("search failed");
///             ExitCode::from(3)
///         });
///     }
///     let dir = tempfile::tempdir().unwrap();
///     fs::write(dir.path().join("a.rs"), "struct A;\nfn rank() {}\n").unwrap();
///     let search = |pattern| {
///         Command::new(env::current_exe().unwrap())
///             .current_dir(dir.path())
///             .args(["regex", pattern])
///             .output()
///             .unwrap()
///     };
///
///     let found = search("fn [a-z]+");
///     assert_eq!(found.status.code(), Some(0));
///     assert_eq!(found.stdout, b"./a.rs:bytes 10..17:lines 2..2: fn rank\n");
///
///     let invalid = search("(");
///     assert_eq!(invalid.status.code(), Some(3));
///     assert_eq!(invalid.stderr, b"search failed\n");
///     ExitCode::SUCCESS
/// }
/// ```
pub fn run_cli() -> Result<ExitCode> {
    let args = Args::parse();
    anyhow::ensure!(
        !(args.batch && args.command.is_some()),
        "--batch requires ranked search"
    );
    #[cfg(feature = "tracing")]
    let _span = {
        init_tracing(args.trace)?;
        tracing::info_span!("rr.cli").entered()
    };

    let config = || {
        Arc::new(ReaperConfig {
            n_grams: args.n_grams,
            stemmer: Stemmer::create(Algorithm::English),
            stop_words: stop_words::get(stop_words::LANGUAGE::English)
                .iter()
                .copied()
                .map(str::to_owned)
                .collect::<HashSet<String>>(),
        })
    };

    let found = match args.mode() {
        CliMode::Regex { pattern, json } => {
            regex::run(args.root(), pattern, args.respect_gitignore, json)?
        }
        CliMode::RegexBatch => {
            regex::batch(args.root(), args.respect_gitignore)?;
            true
        }
        CliMode::Evaluate { data } => {
            evaluate(data, &args, &config())?;
            true
        }
        CliMode::Stats => {
            root::check(args.root())?;
            print_directory_stats(args.root(), &config(), args.respect_gitignore)?;
            true
        }
        CliMode::Batch => {
            ranked::batch(&args, &config())?;
            true
        }
        CliMode::ListThemes => {
            let stdout = io::stdout();
            let terminal = color::Terminal::new(args.color, args.theme, stdout.is_terminal());
            color::list_themes(&mut BufWriter::new(stdout.lock()), terminal)?;
            true
        }
        CliMode::Suggest { issue } => {
            let literals = repo_reaper_query::suggest_literals(issue, &config(), args.top_n);
            let mut out = BufWriter::new(io::stdout().lock());
            if args.json {
                serde_json::to_writer(&mut out, &literals)?;
                writeln!(out)?;
            } else {
                for literal in &literals {
                    writeln!(out, "{literal}")?;
                }
            }
            out.flush()?;
            !literals.is_empty()
        }
        CliMode::RankedOneShot { query } => ranked::run(&args, &config(), query)?,
        CliMode::Live => {
            live_search::run(
                args.directory.clone(),
                config(),
                args.ranking_algorithm.clone(),
                live_search_options(&args),
            )?;
            true
        }
    };
    Ok(if found {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

fn live_search_options(args: &Args) -> live_search::LiveSearchOptions {
    live_search::LiveSearchOptions {
        top_n: args.top_n,
        query_expansion: args.query_expansion,
        feedback_expansion: args.feedback_expansion,
        query_log: args.query_log.clone(),
        index_dir: args.index_dir.clone(),
        reindex: args.reindex,
        respect_gitignore: args.respect_gitignore,
    }
}

fn print_directory_stats(
    directory: &Path,
    config: &ReaperConfig,
    respect_gitignore: bool,
) -> io::Result<()> {
    let mut out = io::stdout().lock();
    writeln!(out, "Indexing files in {}", directory.display())?;
    let corpus = repo_reaper_corpus::FileSystemIndexCorpus::new(directory, None::<&Path>)
        .with_respect_gitignore(respect_gitignore);
    let index =
        InvertedIndex::from_corpus(&corpus, |content: &str| n_gram_transform(content, config))
            .index;
    writeln!(out, "Successfully indexed {} files", index.num_docs())?;
    print_corpus_stats(&mut out, &index.corpus_stats(10))
}

fn print_corpus_stats(out: &mut impl Write, stats: &CorpusStats) -> io::Result<()> {
    writeln!(out, "documents: {}", stats.document_count)?;
    writeln!(out, "total tokens: {}", stats.total_token_count)?;
    writeln!(out, "vocabulary size: {}", stats.vocabulary_size)?;
    writeln!(out, "singleton terms: {}", stats.singleton_term_count)?;
    writeln!(out, "high-frequency terms:")?;

    if stats.high_frequency_terms.is_empty() {
        writeln!(out, "  none")?;
        return Ok(());
    }

    for summary in &stats.high_frequency_terms {
        writeln!(
            out,
            "  {}: collection_frequency={}, document_frequency={}",
            summary.term, summary.collection_frequency, summary.document_frequency
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::{Args, CliMode};

    #[test]
    fn evaluation_requires_an_explicit_dataset() {
        for args in [
            &["rr", "--evaluate"][..],
            &["rr", "--eval-data", "eval.json"],
        ] {
            let err = Args::try_parse_from(args).unwrap_err();
            assert_eq!(err.kind(), clap::error::ErrorKind::MissingRequiredArgument);
        }

        let args = Args::try_parse_from(["rr", "--evaluate", "--eval-data", "eval.json"]).unwrap();
        assert_eq!(
            args.mode(),
            CliMode::Evaluate {
                data: std::path::Path::new("eval.json")
            }
        );
    }

    #[test]
    fn parse_accepts_quoted_positional_query_as_one_search_string() {
        let query = "where do we call await client.connect() and await client.close()";
        let args = Args::try_parse_from(["rr", "--ranking-algorithm", "tfidf", query]).unwrap();

        assert_eq!(args.mode(), CliMode::RankedOneShot { query });
    }

    #[test]
    fn parse_without_query_preserves_live_search_mode() {
        let args = Args::try_parse_from(["rr", "--ranking-algorithm", "tfidf"])
            .expect("args should parse");

        assert_eq!(args.mode(), CliMode::Live);
    }

    #[test]
    fn parse_regex_pattern_uses_regex_subcommand() {
        let args = Args::try_parse_from([
            "rr",
            "--ranking-algorithm",
            "tfidf",
            "regex",
            "auth\\.protect",
        ])
        .expect("regex subcommand should parse");

        assert_eq!(
            args.mode(),
            CliMode::Regex {
                pattern: "auth\\.protect",
                json: false,
            }
        );
    }

    #[test]
    fn parse_respect_gitignore_false_with_query_reaches_one_shot_config() {
        let args = Args::try_parse_from([
            "rr",
            "--ranking-algorithm",
            "tfidf",
            "--respect-gitignore",
            "false",
            "auth()",
        ])
        .expect("respect-gitignore false one-shot query should parse");

        assert!(!args.respect_gitignore);
        assert_eq!(args.mode(), CliMode::RankedOneShot { query: "auth()" });
    }
}
