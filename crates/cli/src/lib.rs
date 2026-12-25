//! The `rr` command line: ranked and regex search over a directory.
//!
//! The crate is one program behind two binaries, `rr` and `repo-reaper-cli`, which both call [`main`].
//! It has no search API of its own. To search from Rust, use the workspace crates it is built from.
//!
//! The arguments select what runs. A query prints one ranked excerpt per file, `-E PATTERN` prints
//! every match, and no query starts an interactive session. `rr -h` summarizes the options and
//! `rr --help` describes every one, with the JSON fields and exit codes.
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
use clap::{CommandFactory, Parser, ValueEnum, ValueHint};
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

const OUTPUT: &str = "Output";
/// Options that only shape a ranked search, which -E does not run.
const REGEX_CONFLICTS: [&str; 20] = [
    "top_n",
    "ranking_algorithm",
    "files",
    "lines",
    "context_lines",
    "explain",
    "suggest",
    "stats",
    "stdin",
    "paths0",
    "rg_json",
    "index_dir",
    "reindex",
    "frozen_index",
    "no_cache",
    "query_expansion",
    "feedback_expansion",
    "n_grams",
    "query_log",
    "eval_data",
];
const MODES: &str = "Other modes";
const PIPES: &str = "Ripgrep input";
const INDEX: &str = "Persistent index";
const TUNING: &str = "Query tuning";
const EVALUATION: &str = "Evaluation";

const STYLES: clap::builder::styling::Styles = {
    use clap::builder::styling::{AnsiColor, Styles};
    Styles::styled()
        .header(AnsiColor::Green.on_default().bold())
        .usage(AnsiColor::Green.on_default().bold())
        .literal(AnsiColor::Cyan.on_default().bold())
        .placeholder(AnsiColor::Cyan.on_default())
        .error(AnsiColor::Red.on_default().bold())
        .valid(AnsiColor::Cyan.on_default().bold())
        .invalid(AnsiColor::Yellow.on_default().bold())
};

const EXAMPLES: &str = "\
Examples:
  rr 'where is the BM25 score computed' crates
  rr 'retry request' -n 3 --json
  rr -E 'fn (rank|score)' crates
  rr --suggest 'Handle readPacket errors in parse_header'

Use --help for every option, the JSON fields and the exit codes.";

const LONG_EXAMPLES: &str = "\
Examples:
  Rank files and print the best excerpt of each:
    rr 'where is the BM25 score computed' crates

  Three hits as JSON, with the score of every term:
    rr 'rank_with_explanations' crates -n 3 --json --explain

  Paths and scores only, for a quick look:
    rr 'cache snapshot' --files

  Every match of a regular expression, or of several:
    rr -E 'fn (rank|score)' crates
    rr -E -e TODO -e FIXME src

  A query or pattern that starts with -:
    rr -E -e '-> Result' src

  Pick search strings from an issue, then rank what ripgrep finds:
    rr --suggest --json 'Handle readPacket errors in parse_header'
    rg --json -C 3 -F readPacket | rr --stdin 'readPacket errors'
    rg -l -0 -F readPacket | rr --paths0 'readPacket errors'

  Many queries over one index, one JSON string per line (add -E for patterns):
    printf '%s\\n' '\"find ranker\"' '\"parse header\"' | rr --batch

  Keep the index between runs:
    rr --index-dir target/index 'changed files cache snapshot'

Text output:
  Ranked hits print PATH:FIRST-LAST, then the excerpt and a blank line; with -l, PATH and
  its score. Regex matches print PATH:LINE:TEXT as grep -n -o does, one line for each
  line a match covers. On a terminal, excerpts in Rust, Python, JavaScript, TypeScript
  and Go are syntax highlighted in the --theme palette.

JSON output:
  Ranked hits are an array of {path, score, start, end, start_byte, end_byte, content,
  coverage}; --files keeps only path and score and --explain adds scores. Regex matches
  are an array of {path, start, end, start_byte, end_byte, content}. Lines are 1-based
  and inclusive; byte offsets are 0-based and end-exclusive. Ranked paths are relative to
  the searched directory; regex paths start with it as given, or ./ by default. --batch
  prints one array per input line.

Exit status:
  0  a search found something, or --batch, --stats, --evaluate or an interactive
     session finished
  1  a search found nothing
  2  invalid arguments, an unreadable search root or another error (printed to stderr)

Shell completions:
  Load them when the shell starts, so they always match the installed rr:
    bash:  echo 'source <(COMPLETE=bash rr)' >> ~/.bashrc
    zsh:   echo 'source <(COMPLETE=zsh rr)' >> ~/.zshrc
    fish:  echo 'COMPLETE=fish rr | source' >> ~/.config/fish/config.fish
  or write a fixed script with --generate.";

/// Ranked and regex search from the command line.
///
/// With a QUERY, rr ranks the files under PATH (default: the current directory) and prints
/// the best excerpt of each, best first. With -E, rr prints every match of QUERY as a
/// regular expression instead. With no QUERY, rr reads queries interactively.
#[derive(Parser, Debug)]
#[command(name = "rr", version, styles = STYLES, max_term_width = 100)]
#[command(args_override_self = true)]
#[command(after_help = EXAMPLES, after_long_help = LONG_EXAMPLES)]
#[command(group(clap::ArgGroup::new("text").multiple(true).args(["query", "regexp"])))]
#[command(group(clap::ArgGroup::new("ranked").multiple(true).args(["query", "regexp", "batch"])))]
#[command(group(clap::ArgGroup::new("excerpts").multiple(true).args(["query", "regexp", "batch", "eval_passages"])))]
#[command(group(clap::ArgGroup::new("json_output").multiple(true).args(["json", "batch"])))]
struct Args {
    /// What to search for. Omit it to search interactively.
    #[arg(value_name = "QUERY", conflicts_with_all = ["evaluate", "eval_data", "stats"])]
    query: Option<String>,

    /// Directory or file to search [default: .]
    #[arg(value_name = "PATH", value_hint = ValueHint::AnyPath, requires = "query", conflicts_with = "directory")]
    path: Option<PathBuf>,

    /// Print every match of QUERY as a regular expression, like grep -E
    ///
    /// Patterns use Rust regex syntax, every match is checked against the file, and a match
    /// may span lines. The ranking, excerpt and index options do not apply.
    #[arg(short = 'E', long, visible_alias = "extended-regexp", requires = "ranked", conflicts_with_all = REGEX_CONFLICTS)]
    regex: bool,

    /// Search for PATTERN, even if it starts with -; then a positional argument is PATH
    ///
    /// Repeat it to give several, as in grep: -E prints matches of any of them, and a ranked
    /// search looks for all of their words.
    #[arg(short = 'e', long, value_name = "PATTERN", allow_hyphen_values = true, action = clap::ArgAction::Append, conflicts_with_all = ["evaluate", "eval_data", "stats"])]
    regexp: Vec<String>,

    /// Number of results
    #[arg(short = 'n', long, value_name = "N", visible_alias = "limit", short_alias = 't', default_value = "10", value_parser = positive)]
    top_n: usize,

    /// Ranking algorithm
    #[arg(short, long, value_name = "ALGO", visible_alias = "ranker", default_value = "code", value_parser = ranker(), ignore_case = true)]
    ranking_algorithm: RankingAlgo,

    /// Directory or file to search, like PATH
    #[arg(short, long, value_name = "PATH", value_hint = ValueHint::AnyPath, default_value = ".", hide_default_value = true)]
    directory: PathBuf,

    /// Include files that Git ignores
    #[arg(long, aliases = ["no-ignore", "no-ignore-vcs"])]
    no_gitignore: bool,

    /// Respect Git ignore rules inside a Git repository (replaced by --no-gitignore)
    #[arg(long, value_name = "BOOL", default_value_t = true, action = clap::ArgAction::Set, hide = true)]
    respect_gitignore: bool,

    /// Print JSON instead of text
    ///
    /// Works with ranked search, -E, --suggest, --stats and --eval-data. The fields are listed
    /// at the end of --help.
    #[arg(long, help_heading = OUTPUT)]
    json: bool,

    /// Print paths and scores without reading excerpts
    #[arg(short = 'l', long, visible_alias = "files-with-matches", requires = "ranked", help_heading = OUTPUT)]
    files: bool,

    /// Most source lines per hit, also capped at 4096 bytes
    #[arg(long, value_name = "N", default_value_t = repo_reaper_passages::DEFAULT_LINES, value_parser = positive, conflicts_with = "files", help_heading = OUTPUT)]
    lines: usize,

    /// Share N lines across all hits, giving earlier ranks more
    ///
    /// Each hit is still capped at 4096 bytes. Replaces --lines.
    #[arg(long, value_name = "N", requires = "excerpts", conflicts_with_all = ["lines", "files", "suggest"], value_parser = positive, help_heading = OUTPUT)]
    context_lines: Option<usize>,

    /// Add per-term, field, position and file quality scores (needs --json or --batch)
    #[arg(long, requires = "json_output", help_heading = OUTPUT)]
    explain: bool,

    /// When to color text output
    #[arg(long, value_name = "WHEN", value_enum, default_value_t = ColorChoice::Auto, help_heading = OUTPUT)]
    color: ColorChoice,

    /// Palette for colored excerpts, from --list-themes
    #[arg(long, env = "RR_THEME", value_name = "NAME", default_value = "ansi", value_parser = color::theme::parse, help_heading = OUTPUT)]
    theme: &'static color::theme::Theme,

    /// Print search strings worth passing to `rg -F`, picked from QUERY
    ///
    /// Reads no files, so it works before you know where to look. The best string comes
    /// first, and -n limits how many are printed.
    #[arg(long, requires = "text", conflicts_with_all = ["files", "explain", "rg_json", "stdin", "index_dir", "path", "query_log"], help_heading = MODES)]
    suggest: bool,

    /// Read one JSON string query per line on stdin and print one JSON array per line
    ///
    /// The index is built once, so this is the fast way to run many queries; with -E each
    /// line is a pattern. Each answer is flushed before the next line is read.
    #[arg(long, conflicts_with_all = ["query", "regexp", "evaluate", "eval_data", "stats", "stdin", "rg_json", "query_log"], help_heading = MODES)]
    batch: bool,

    /// Print document, token and vocabulary counts and the N most frequent terms
    #[arg(long, help_heading = MODES)]
    stats: bool,

    /// Print the --theme names, each with a sample hit when output is colored
    #[arg(long, conflicts_with_all = ["query", "regexp", "batch", "evaluate", "eval_data", "stats", "stdin", "paths0", "rg_json", "query_log"], hide_short_help = true, help_heading = MODES)]
    list_themes: bool,

    /// Write shell completions or a man page to stdout
    #[arg(long, value_name = "KIND", value_enum, exclusive = true, hide_short_help = true, help_heading = MODES)]
    generate: Option<Generate>,

    /// Rank only the ripgrep --json matches and context read from stdin
    #[arg(long, requires = "text", conflicts_with_all = ["rg_json", "index_dir"], help_heading = PIPES)]
    stdin: bool,

    /// Rank whole files named on stdin, each ending in NUL, as `rg -l -0` prints them
    #[arg(long, requires = "text", conflicts_with_all = ["stdin", "rg_json", "suggest", "batch", "index_dir"], help_heading = PIPES)]
    paths0: bool,

    /// Add ripgrep --json matches from FILE, or - for stdin, to the directory search
    #[arg(long, requires = "text", value_name = "FILE", value_hint = ValueHint::FilePath, help_heading = PIPES)]
    rg_json: Option<PathBuf>,

    /// Save the ranked index in DIR and update it on later runs
    #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath, visible_alias = "cache-dir", help_heading = INDEX)]
    index_dir: Option<PathBuf>,

    /// Rebuild the saved index even if it is current
    #[arg(long, visible_alias = "refresh-cache", requires = "index_dir", help_heading = INDEX)]
    reindex: bool,

    /// Use the saved index without checking for edits
    ///
    /// Only safe on a checkout that has not changed since the index was saved. A missing or
    /// incompatible index is an error.
    #[arg(long, requires_all = ["index_dir", "ranked"], conflicts_with_all = ["reindex", "rg_json", "no_cache"], help_heading = INDEX)]
    frozen_index: bool,

    /// Keep the index in memory only (the default without --index-dir)
    #[arg(long, conflicts_with_all = ["index_dir", "reindex"], hide_short_help = true, help_heading = INDEX)]
    no_cache: bool,

    /// Expand known abbreviations in the query
    #[arg(long, help_heading = TUNING)]
    query_expansion: bool,

    /// Add terms from the top results to the query (experimental)
    #[arg(long, help_heading = TUNING)]
    feedback_expansion: bool,

    /// Token n-gram width for the rankers other than code, bm25f and bm25-proximity
    #[arg(long, value_name = "N", default_value_t = 1, value_parser = positive, hide_short_help = true, help_heading = TUNING)]
    n_grams: usize,

    /// Append each interactive query and its ranking to FILE as JSON Lines
    #[arg(long, value_name = "FILE", value_hint = ValueHint::FilePath, conflicts_with_all = ["query", "regexp", "stats", "evaluate", "eval_data"], hide_short_help = true, help_heading = TUNING)]
    query_log: Option<PathBuf>,

    /// Score retrieval against the judgments in FILE
    ///
    /// FILE is JSON naming a corpus, either a local directory or a Git repository and commit,
    /// with queries and the files expected for each.
    #[arg(long, value_name = "FILE", value_hint = ValueHint::FilePath, hide_short_help = true, help_heading = EVALUATION)]
    eval_data: Option<PathBuf>,

    /// Run an evaluation (implied by --eval-data)
    #[arg(long, requires = "eval_data", hide = true)]
    evaluate: bool,

    /// Evaluation report format (--json is the same as --eval-format json)
    #[arg(long, value_name = "FORMAT", value_enum, default_value = "pretty", requires = "eval_data", hide_short_help = true, help_heading = EVALUATION)]
    eval_format: EvalOutputFormat,

    /// Add predicted source ranges, in query and rank order, to the JSON report
    #[arg(long, requires = "eval_data", conflicts_with = "eval_compare", hide_short_help = true, help_heading = EVALUATION)]
    eval_passages: bool,

    /// Compare the report with a saved JSON report and fail on regressions
    #[arg(long, value_name = "FILE", value_hint = ValueHint::FilePath, requires = "eval_data", hide_short_help = true, help_heading = EVALUATION)]
    eval_compare: Option<PathBuf>,

    /// How far a metric may fall below the baseline before --eval-compare fails
    #[arg(long, value_name = "DELTA", default_value_t = 0.0, requires = "eval_compare", hide_short_help = true, help_heading = EVALUATION)]
    eval_regression_threshold: f64,

    /// Where to clone a Git evaluation corpus
    #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath, default_value = "target/eval/repo", requires = "eval_data", hide_short_help = true, help_heading = EVALUATION)]
    eval_workdir: PathBuf,

    /// Delete and clone --eval-workdir again
    #[arg(long, requires = "eval_data", hide_short_help = true, help_heading = EVALUATION)]
    fresh: bool,

    /// Write the ranking features of every evaluated query to FILE as JSON Lines
    #[arg(long, value_name = "FILE", value_hint = ValueHint::FilePath, requires = "eval_data", hide_short_help = true, help_heading = EVALUATION)]
    export_features: Option<PathBuf>,

    /// Print phase durations and counts to stderr (RR_TRACE=debug or trace for more)
    #[cfg(feature = "tracing")]
    #[arg(long, hide_short_help = true)]
    trace: bool,
}

/// The rankers, with help for each. Parsing goes through [`RankingAlgo`]'s
/// own names, so the two cannot disagree.
#[derive(Clone, Copy, Debug, ValueEnum)]
enum Ranker {
    /// Field-weighted evidence tuned for code, from identifiers to pasted issues
    Code,
    /// BM25 plus a bonus for phrases and nearby terms
    #[value(alias = "proximity")]
    Bm25Proximity,
    /// BM25 with a weight for each field
    Bm25f,
    /// Term frequency, rarity and document length
    Bm25,
    /// Angle between query and document TF-IDF vectors
    Cosim,
    /// Query likelihood with Dirichlet smoothing
    #[value(aliases = ["ql-dirichlet", "query-likelihood"])]
    Ql,
    /// Query likelihood with Jelinek-Mercer smoothing
    #[value(alias = "jelinek-mercer")]
    QlJm,
    /// Length-normalized term frequency times rarity
    Tfidf,
}

fn ranker() -> impl clap::builder::TypedValueParser<Value = RankingAlgo> {
    use clap::builder::TypedValueParser as _;
    clap::builder::EnumValueParser::<Ranker>::new().map(|ranker| {
        let name = ranker.to_possible_value().expect("no ranker is skipped");
        name.get_name()
            .parse()
            .expect("every ranker name is a RankingAlgo")
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ColorChoice {
    /// Color when stdout is a terminal and NO_COLOR is unset
    Auto,
    /// Always color, even through a pipe
    Always,
    /// Never color
    Never,
}

impl ColorChoice {
    fn enabled(self, terminal: bool) -> bool {
        match self {
            Self::Always => true,
            Self::Never => false,
            Self::Auto => terminal && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty()),
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Generate {
    /// A roff man page: rr --generate man > rr.1
    Man,
    /// Bash completions: rr --generate complete-bash > /etc/bash_completion.d/rr
    CompleteBash,
    /// Zsh completions: rr --generate complete-zsh > ~/.zfunc/_rr
    CompleteZsh,
    /// Fish completions: rr --generate complete-fish > ~/.config/fish/completions/rr.fish
    CompleteFish,
    /// PowerShell completions
    CompletePowershell,
    /// Elvish completions
    CompleteElvish,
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
        self.path.as_deref().unwrap_or(&self.directory)
    }

    fn mode(&self) -> CliMode<'_> {
        if self.regex {
            return match &self.query {
                Some(pattern) => CliMode::Regex {
                    pattern,
                    json: self.json,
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
/// closed before it finishes printing, as in `rr -E fn | head -1`. Regressions found by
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
///     let invalid = rr(&["-E", "("]);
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
///             .args(["-E", pattern])
///             .output()
///             .unwrap()
///     };
///
///     let found = search("fn [a-z]+");
///     assert_eq!(found.status.code(), Some(0));
///     assert_eq!(found.stdout, b"./a.rs:2:fn rank\n");
///
///     let invalid = search("(");
///     assert_eq!(invalid.status.code(), Some(3));
///     assert_eq!(invalid.stderr, b"search failed\n");
///     ExitCode::SUCCESS
/// }
/// ```
pub fn run_cli() -> Result<ExitCode> {
    // With COMPLETE=$SHELL in the environment, print completions and exit.
    clap_complete::CompleteEnv::with_factory(Args::command).complete();
    let mut args = parse();
    if let Some(kind) = args.generate {
        generate(kind)?;
        return Ok(ExitCode::SUCCESS);
    }
    args.respect_gitignore &= !args.no_gitignore;
    if args.json && args.eval_data.is_some() {
        args.eval_format = EvalOutputFormat::Json;
    }
    anyhow::ensure!(
        !(args.json && args.mode() == CliMode::Live),
        "--json needs a QUERY; use --batch to read queries from stdin"
    );
    if let CliMode::RankedOneShot { query } = args.mode()
        && let Some(path) = &args.path
        && std::fs::symlink_metadata(path).is_err()
        && near_regex(query)
    {
        anyhow::bail!(
            "invalid search root '{}'\n\n  tip: to search with a regular expression, run: rr -E PATTERN [PATH]",
            path.display()
        );
    }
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
        CliMode::Regex { pattern, json } => regex::run(
            args.root(),
            pattern,
            args.respect_gitignore,
            json,
            args.color,
        )?,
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
            print_directory_stats(&args, &config())?;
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
        color: args.color,
    }
}

/// Parses the process arguments, exiting on invalid ones as [`Args::parse`] does.
fn parse() -> Args {
    try_parse_from(std::env::args_os()).unwrap_or_else(|err| err.exit())
}

/// Parses `argv`, including its program name, with the checks clap cannot express.
///
/// Clap lets an argument that `requires` another go unpaired when a conflicting
/// argument is present, so `rr --eval-format json QUERY` would pass. Flags that
/// only shape an evaluation are checked here instead. A pattern given with -e
/// frees the first positional argument for PATH, as in grep.
fn try_parse_from(
    argv: impl IntoIterator<Item = impl Into<std::ffi::OsString>>,
) -> Result<Args, clap::Error> {
    use clap::{
        FromArgMatches,
        error::{ContextKind, ContextValue, ErrorKind},
        parser::ValueSource,
    };
    const EVALUATION_ONLY: [&str; 7] = [
        "eval_format",
        "eval_passages",
        "eval_compare",
        "eval_regression_threshold",
        "eval_workdir",
        "fresh",
        "export_features",
    ];
    let argv: Vec<std::ffi::OsString> = argv.into_iter().map(Into::into).collect();
    let mut command = Args::command();
    let matches = command.try_get_matches_from_mut(&argv).map_err(|mut err| {
        if !matches!(
            err.kind(),
            ErrorKind::DisplayHelp | ErrorKind::DisplayVersion
        ) && argv.get(1).is_some_and(|first| first == "regex")
        {
            err.insert(
                ContextKind::Suggested,
                ContextValue::StyledStrs(vec![
                    "the regex command is now the -E flag: rr -E PATTERN [PATH]".into(),
                ]),
            );
        }
        err
    })?;
    let explicit = |id| matches.value_source(id) == Some(ValueSource::CommandLine);
    if !explicit("eval_data")
        && let Some(id) = EVALUATION_ONLY.into_iter().find(|id| explicit(id))
    {
        let flag = command
            .get_arguments()
            .find(|arg| arg.get_id() == id)
            .and_then(clap::Arg::get_long)
            .unwrap_or(id);
        return Err(command.error(
            ErrorKind::MissingRequiredArgument,
            format!("--{flag} only applies to an evaluation; add --eval-data <FILE>"),
        ));
    }
    let mut args = Args::from_arg_matches(&matches).map_err(|err| err.format(&mut command))?;
    if args.regexp.is_empty() {
        return Ok(args);
    }
    if let Some(first) = args.query.take() {
        if let Some(extra) = &args.path {
            return Err(command.error(
                ErrorKind::UnknownArgument,
                format!("unexpected argument '{}' found", extra.display()),
            ));
        }
        if explicit("directory") {
            return Err(command.error(
                ErrorKind::ArgumentConflict,
                "the argument '--directory <PATH>' cannot be used with '[PATH]'",
            ));
        }
        args.path = Some(first.into());
    }
    let patterns = std::mem::take(&mut args.regexp);
    args.query = Some(match patterns.as_slice() {
        [one] => one.clone(),
        _ if args.regex => patterns
            .iter()
            .map(|pattern| format!("(?:{pattern})"))
            .collect::<Vec<_>>()
            .join("|"),
        _ => patterns.join(" "),
    });
    Ok(args)
}

/// Whether a ranked query was probably meant to start a regex search, as in the
/// `rr regex PATTERN` that -E replaced or a typo of it.
fn near_regex(query: &str) -> bool {
    const TARGET: &[u8] = b"regex";
    let query = query.as_bytes();
    if query.len() < 3 || query.len() > 7 {
        return false;
    }
    let mut row: Vec<usize> = (0..=TARGET.len()).collect();
    for (i, &a) in query.iter().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, &b) in TARGET.iter().enumerate() {
            let next = (row[j + 1] + 1)
                .min(row[j] + 1)
                .min(diagonal + usize::from(!a.eq_ignore_ascii_case(&b)));
            diagonal = row[j + 1];
            row[j + 1] = next;
        }
    }
    row[TARGET.len()] <= 2
}

fn generate(kind: Generate) -> Result<()> {
    use clap_complete::Shell;
    let mut command = Args::command();
    let mut out = BufWriter::new(io::stdout().lock());
    let shell = match kind {
        Generate::Man => {
            clap_mangen::Man::new(command).render(&mut out)?;
            out.flush()?;
            return Ok(());
        }
        Generate::CompleteBash => Shell::Bash,
        Generate::CompleteZsh => Shell::Zsh,
        Generate::CompleteFish => Shell::Fish,
        Generate::CompletePowershell => Shell::PowerShell,
        Generate::CompleteElvish => Shell::Elvish,
    };
    clap_complete::generate(shell, &mut command, "rr", &mut out);
    out.flush()?;
    Ok(())
}

fn print_directory_stats(args: &Args, config: &ReaperConfig) -> Result<()> {
    let directory = args.root();
    if io::stderr().is_terminal() {
        eprintln!("Indexing files in {}", directory.display());
    }
    let corpus = repo_reaper_corpus::FileSystemIndexCorpus::new(directory, None::<&Path>)
        .with_respect_gitignore(args.respect_gitignore);
    let index =
        InvertedIndex::from_corpus(&corpus, |content: &str| n_gram_transform(content, config))
            .index;
    let stats = index.corpus_stats(args.top_n);
    let mut out = BufWriter::new(io::stdout().lock());
    if args.json {
        serde_json::to_writer(&mut out, &stats)?;
        writeln!(out)?;
    } else {
        print_corpus_stats(&mut out, &stats)?;
    }
    out.flush()?;
    Ok(())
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
    fn the_command_definition_is_consistent() {
        // Catches conflicting names, missing ids in groups and similar mistakes.
        <Args as clap::CommandFactory>::command().debug_assert();
    }

    #[test]
    fn evaluation_requires_an_explicit_dataset() {
        let err = Args::try_parse_from(["rr", "--evaluate"]).unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::MissingRequiredArgument);

        // --eval-data alone starts an evaluation, and --evaluate is still accepted.
        for args in [
            &["rr", "--eval-data", "eval.json"][..],
            &["rr", "--evaluate", "--eval-data", "eval.json"],
        ] {
            let args = Args::try_parse_from(args).unwrap();
            assert_eq!(
                args.mode(),
                CliMode::Evaluate {
                    data: std::path::Path::new("eval.json")
                }
            );
        }
    }

    #[test]
    fn regex_mode_is_a_flag_anywhere_on_the_line() {
        for args in [
            &["rr", "-E", "--json", "fn"][..],
            &["rr", "--json", "fn", "-E"],
            &["rr", "fn", "--regex", "--json"],
            &["rr", "--extended-regexp", "--json", "-e", "fn"],
        ] {
            let args = super::try_parse_from(args).unwrap();
            assert_eq!(
                args.mode(),
                CliMode::Regex {
                    pattern: "fn",
                    json: true
                }
            );
        }
        // "regex" and "help" are ordinary queries now.
        for word in ["regex", "help"] {
            let args = super::try_parse_from(["rr", word]).unwrap();
            assert_eq!(args.mode(), CliMode::RankedOneShot { query: word });
        }
    }

    #[test]
    fn explicit_patterns_may_start_with_a_dash_and_free_the_positional_for_path() {
        let args = super::try_parse_from(["rr", "-E", "-e", "-> Result", "src"]).unwrap();
        assert_eq!(
            args.mode(),
            CliMode::Regex {
                pattern: "-> Result",
                json: false
            }
        );
        assert_eq!(args.root(), std::path::Path::new("src"));

        let args = super::try_parse_from(["rr", "-E", "-e", "TODO", "-e", "a|b"]).unwrap();
        assert_eq!(args.query.as_deref(), Some("(?:TODO)|(?:a|b)"));
        let args = super::try_parse_from(["rr", "-e", "retry", "-e", "--backoff"]).unwrap();
        assert_eq!(
            args.mode(),
            CliMode::RankedOneShot {
                query: "retry --backoff"
            }
        );

        for bad in [
            &["rr", "-e", "x", "src", "extra"][..],
            &["rr", "-e", "x", "src", "-d", "other"],
        ] {
            assert!(super::try_parse_from(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn evaluation_flags_need_an_evaluation() {
        let err = super::try_parse_from(["rr", "--eval-format", "json", "q"]).unwrap_err();
        assert!(err.to_string().contains("add --eval-data"), "{err}");
        assert!(super::try_parse_from(["rr", "--eval-data", "e.json", "--fresh"]).is_ok());
    }

    #[test]
    fn the_old_regex_command_points_at_the_flag() {
        let err = super::try_parse_from(["rr", "regex", "fn", "src", "extra"]).unwrap_err();
        assert!(err.to_string().contains("rr -E PATTERN"), "{err}");
    }

    #[test]
    fn rankers_parse_by_name_and_alias_and_list_the_choices_otherwise() {
        for (name, expected) in [
            ("code", "code"),
            ("proximity", "bm25-proximity"),
            ("query-likelihood", "ql"),
            ("jelinek-mercer", "ql-jm"),
            ("tfidf", "tfidf"),
            ("BM25", "bm25"),
            ("TFIDF", "tfidf"),
        ] {
            let args = Args::try_parse_from(["rr", "-r", name, "q"]).unwrap();
            let canonical: repo_reaper_ranking::RankingAlgo = expected.parse().unwrap();
            assert_eq!(
                format!("{:?}", args.ranking_algorithm),
                format!("{canonical:?}")
            );
        }
        let err = Args::try_parse_from(["rr", "-r", "bogus", "q"]).unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::InvalidValue);
        assert!(err.to_string().contains("bm25-proximity"), "{err}");
    }

    #[test]
    fn repeated_options_keep_the_last_value() {
        let args =
            Args::try_parse_from(["rr", "-n", "3", "q", "--top-n", "5", "-l", "-l"]).unwrap();
        assert_eq!(args.top_n, 5);
        assert!(args.files);
    }

    #[test]
    fn regex_typos_are_recognized() {
        for typo in ["regex", "rgex", "regx", "regexp", "Regex", "rege"] {
            assert!(super::near_regex(typo), "{typo}");
        }
        for query in ["re", "retry", "parse header", "fn"] {
            assert!(!super::near_regex(query), "{query}");
        }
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
