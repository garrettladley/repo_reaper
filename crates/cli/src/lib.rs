use std::{
    collections::HashSet,
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    process::ExitCode,
    sync::Arc,
};

use anyhow::Result;
use clap::{Parser, Subcommand};
use eval::{EvalOutputFormat, evaluate_training};
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
use repo_reaper_index::{CorpusStats, InvertedIndex};
use repo_reaper_ranking::RankingAlgo;
use repo_reaper_regex_search::{RegexMatchRef, RegexSearchEngine};
use repo_reaper_tokenizer::{Config as ReaperConfig, n_gram_transform};
use rust_stemmers::{Algorithm, Stemmer};

mod eval;
mod grep;
mod live_search;
mod ranked;

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
#[command(group(clap::ArgGroup::new("ranked").args(["query", "batch"])))]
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
    #[arg(long, requires = "query", conflicts_with_all = ["stdin","rg_json","suggest","batch","index_dir"])]
    paths0: bool,
    /// Augment directory results with ripgrep --json input from FILE or -
    #[arg(long, requires = "query", value_name = "FILE")]
    rg_json: Option<PathBuf>,
    /// Maximum source lines per hit, also bounded to 4096 bytes
    #[arg(long, default_value_t = repo_reaper_passages::DEFAULT_LINES, value_parser = positive, conflicts_with = "files")]
    lines: usize,
    /// Evaluate the training set
    #[clap(short, long, default_value = "false")]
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
    /// Evaluation data JSON
    #[clap(long, default_value = "./data/train.json")]
    eval_data: PathBuf,
    /// Directory used for a cloned Git evaluation corpus
    #[clap(long, default_value = "./data/repo")]
    eval_workdir: PathBuf,
    /// Remove and reclone the Git evaluation workdir before evaluating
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
        pattern: String,
        /// Restrict the regular expression to this directory or file
        #[arg(value_name = "PATH", conflicts_with = "directory")]
        path: Option<PathBuf>,
    },
}

#[derive(Debug, PartialEq, Eq)]
enum CliMode<'a> {
    Regex { pattern: &'a str },
    Evaluate,
    Stats,
    Batch,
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
    fn root(&self) -> &Path {
        match self.command.as_ref() {
            Some(Commands::Regex {
                path: Some(path), ..
            }) => path,
            _ => self.path.as_deref().unwrap_or(&self.directory),
        }
    }

    fn mode(&self) -> CliMode<'_> {
        if let Some(Commands::Regex { pattern, .. }) = &self.command {
            return CliMode::Regex { pattern };
        }

        if self.evaluate {
            return CliMode::Evaluate;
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

/// Search commands use 0 for hits, 1 for no results and 2 for errors.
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
                .par_iter()
                .map(|word| word.to_string())
                .collect::<HashSet<String>>(),
        })
    };

    let found = match args.mode() {
        CliMode::Regex { pattern } => {
            run_regex_search(args.root(), pattern, args.respect_gitignore)?
        }
        CliMode::Evaluate => {
            evaluate_training(&args, &config())?;
            true
        }
        CliMode::Stats => {
            print_directory_stats(args.root(), &config(), args.respect_gitignore);
            true
        }
        CliMode::Batch => {
            ranked::batch(&args, &config())?;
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

fn print_directory_stats(directory: &Path, config: &ReaperConfig, respect_gitignore: bool) {
    println!("Indexing files in {}", directory.display());
    let corpus = repo_reaper_index::FileSystemIndexCorpus::new(directory, None::<&Path>)
        .with_respect_gitignore(respect_gitignore);
    let index =
        InvertedIndex::from_corpus(&corpus, |content: &str| n_gram_transform(content, config))
            .index;
    println!("Successfully indexed {} files", index.num_docs());
    print_corpus_stats(&index.corpus_stats(10));
}

fn print_corpus_stats(stats: &CorpusStats) {
    println!("documents: {}", stats.document_count);
    println!("total tokens: {}", stats.total_token_count);
    println!("vocabulary size: {}", stats.vocabulary_size);
    println!("singleton terms: {}", stats.singleton_term_count);
    println!("high-frequency terms:");

    if stats.high_frequency_terms.is_empty() {
        println!("  none");
        return;
    }

    for summary in &stats.high_frequency_terms {
        println!(
            "  {}: collection_frequency={}, document_frequency={}",
            summary.term, summary.collection_frequency, summary.document_frequency
        );
    }
}

fn run_regex_search(directory: &Path, pattern: &str, respect_gitignore: bool) -> Result<bool> {
    let mut output = BufWriter::new(io::stdout().lock());
    let mut first = true;
    let count = RegexSearchEngine::new(directory)
        .with_respect_gitignore(respect_gitignore)
        .visit_borrowed(pattern, |row| {
            print_regex_match(&mut output, row)?;
            if first {
                output.flush()?;
                first = false;
            }
            Ok(())
        })?;
    output.flush()?;
    Ok(count != 0)
}

fn print_regex_match(output: &mut impl Write, match_: RegexMatchRef<'_>) -> io::Result<()> {
    let line_start = match_.line_range.start();
    let line_end = match_.line_range.end();
    let matched_text = MatchText(match_.matched_text);
    writeln!(
        output,
        "{path}:bytes {byte_start}..{byte_end}:lines {line_start}..{line_end}: {matched_text}",
        path = match_.path.display(),
        byte_start = match_.byte_range.start,
        byte_end = match_.byte_range.end,
    )
}

struct MatchText<'a>(&'a str);

impl std::fmt::Display for MatchText<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut from = 0;
        for (offset, c) in self.0.char_indices() {
            if matches!(c, ' '..='~') && !matches!(c, '\\' | '\'' | '"') {
                continue;
            }
            f.write_str(&self.0[from..offset])?;
            std::fmt::Display::fmt(&c.escape_debug(), f)?;
            from = offset + c.len_utf8();
        }
        f.write_str(&self.0[from..])
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::{Args, CliMode};

    #[test]
    fn streamed_regex_text_matches_per_character_escaping() {
        let ascii = String::from_iter((0..=u8::MAX).map(char::from));
        for text in [ascii.as_str(), "", "no escapes", "λ\n🍕'\u{301}\\\t\""] {
            let old: String = text.chars().flat_map(char::escape_debug).collect();
            assert_eq!(format!("{}", super::MatchText(text)), old);
        }
    }

    #[test]
    fn parse_accepts_quoted_positional_query_as_one_search_string() {
        let args = Args::try_parse_from([
            "rr",
            "--ranking-algorithm",
            "tfidf",
            "where do we call clerk await auth.protect() and await auth()",
        ])
        .expect("positional query should parse");

        assert_eq!(
            args.mode(),
            CliMode::RankedOneShot {
                query: "where do we call clerk await auth.protect() and await auth()"
            }
        );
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
                pattern: "auth\\.protect"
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
