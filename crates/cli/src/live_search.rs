use std::{
    collections::HashMap,
    env,
    fs::OpenOptions,
    io::{IsTerminal, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use anyhow::{Context, Result};
use jiff::Timestamp;
use notify::{EventKind, RecursiveMode, Watcher};
use repo_reaper_cache::{Layout, Tracker, prepare};
use repo_reaper_engine::SearchEngine;
use repo_reaper_index::{FileSystemIndexCorpus, InvertedIndex};
use repo_reaper_query::{AnalyzedQuery, QueryExpansionConfig};
use repo_reaper_ranking::{RankingAlgo, Score, Scored};
use repo_reaper_tokenizer::{Config as ReaperConfig, n_gram_transform};

pub(crate) struct LiveSearchOptions {
    pub(crate) top_n: usize,
    pub(crate) query_expansion: bool,
    pub(crate) feedback_expansion: bool,
    pub(crate) index_dir: Option<PathBuf>,
    pub(crate) reindex: bool,
    pub(crate) respect_gitignore: bool,
    pub(crate) query_log: Option<PathBuf>,
}

impl LiveSearchOptions {
    fn layout(&self, algo: &RankingAlgo) -> Layout {
        Layout {
            fielded: algo.needs_fielded_index(),
            respect_gitignore: self.respect_gitignore,
        }
    }
}

pub(crate) fn run(
    directory: PathBuf,
    config: Arc<ReaperConfig>,
    algo: RankingAlgo,
    options: LiveSearchOptions,
) -> Result<()> {
    let directory = directory.canonicalize().context("invalid search root")?;
    let ui = TerminalUi::new();
    ui.status("index", &format!("{} preparing", directory.display()));

    // The watcher only marks the corpus dirty. A burst of events needs one
    // reconciliation on the next search, including renames and ignore changes.
    let dirty = Arc::new(AtomicBool::new(false));
    let flagged = dirty.clone();
    let cache = options
        .index_dir
        .as_ref()
        .and_then(|p| p.canonicalize().ok());
    let mut watcher = notify::recommended_watcher(move |result: notify::Result<notify::Event>| {
        if let Ok(event) = &result
            && !event.need_rescan()
            && (matches!(event.kind, EventKind::Access(_))
                || (!event.paths.is_empty()
                    && event
                        .paths
                        .iter()
                        .all(|p| cache.as_ref().is_some_and(|c| p.starts_with(c)))))
        {
            return;
        }
        flagged.store(true, Ordering::Release);
    })
    .ok();
    let watching = watcher
        .as_mut()
        .is_some_and(|w| w.watch(&directory, RecursiveMode::Recursive).is_ok());
    if !watching {
        ui.detail("No filesystem notifications. Checking for changes before each query.");
    }

    let loaded = prepare(
        &directory,
        options.index_dir.as_deref(),
        &config,
        options.layout(&algo),
        options.reindex,
        None,
    )?;
    if let Some(dir) = &options.index_dir {
        ui.status(
            "cache",
            &format!(
                "{:?} ({})",
                loaded.status,
                file_size_label(&dir.join("ranked.rr"))
            ),
        );
    }
    let engine = SearchEngine::new(loaded.index);
    ui.status("ready", &format!("{} files indexed", engine.num_docs()?));
    run_repl(
        config,
        algo,
        options,
        engine,
        loaded.tracker.context("missing refresh state")?,
        || !watching || dirty.swap(false, Ordering::AcqRel),
    )
}

pub(crate) fn run_once(
    directory: PathBuf,
    config: Arc<ReaperConfig>,
    algo: RankingAlgo,
    options: LiveSearchOptions,
    query: &str,
) -> Result<()> {
    let query = analyze_query(
        &config,
        &algo,
        query,
        options.query_expansion,
        options.feedback_expansion,
    );
    let index = prepare_ranked_search(&directory, &config, &algo, &options, &query)?;
    let ranking = search_ranked(
        &SearchEngine::new(index),
        &algo,
        &query,
        options.top_n,
        options.feedback_expansion,
    )?;
    print_one_shot_results(&ranking);
    Ok(())
}

#[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.prepare", skip_all, fields(cache = options.index_dir.is_some(), reindex = options.reindex)))]
fn prepare_ranked_search(
    directory: &Path,
    config: &ReaperConfig,
    algo: &RankingAlgo,
    options: &LiveSearchOptions,
    query: &AnalyzedQuery,
) -> Result<InvertedIndex> {
    let directory = directory.canonicalize().context("invalid search root")?;
    let layout = options.layout(algo);
    if let Some(dir) = &options.index_dir {
        let local = matches!(
            algo,
            RankingAlgo::Code
                | RankingAlgo::BM25(_)
                | RankingAlgo::BM25F(_)
                | RankingAlgo::BM25Proximity(_, _)
                | RankingAlgo::TFIDF
        );
        let terms = (local && !options.feedback_expansion).then(|| {
            query
                .terms()
                .map(|(term, _)| term)
                .chain(query.phrases().iter().flat_map(|p| p.terms.iter()))
                .collect()
        });
        return Ok(prepare(
            &directory,
            Some(dir),
            config,
            layout,
            options.reindex,
            terms.as_ref(),
        )?
        .index);
    }

    // One-shot searches without persistence avoid computing content digests.
    let prefix = if directory.is_file() {
        directory.parent()
    } else {
        Some(directory.as_path())
    };
    let corpus = FileSystemIndexCorpus::new(&directory, prefix)
        .with_respect_gitignore(layout.respect_gitignore);
    Ok(if layout.fielded {
        InvertedIndex::from_corpus_fielded(&corpus, config).index
    } else {
        InvertedIndex::from_corpus(&corpus, |s| n_gram_transform(s, config)).index
    })
}

fn file_size_label(path: &Path) -> String {
    std::fs::metadata(path)
        .map(|metadata| human_bytes(metadata.len()))
        .unwrap_or_else(|_| "unknown size".to_string())
}

fn human_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;

    match bytes {
        0..1024 => format!("{bytes} B"),
        1024..1_048_576 => format!("{:.1} KiB", bytes as f64 / KIB),
        1_048_576..1_073_741_824 => format!("{:.1} MiB", bytes as f64 / MIB),
        _ => format!("{:.1} GiB", bytes as f64 / GIB),
    }
}

fn run_repl(
    config: Arc<ReaperConfig>,
    algo: RankingAlgo,
    options: LiveSearchOptions,
    engine: SearchEngine,
    mut tracker: Tracker,
    changed: impl Fn() -> bool,
) -> Result<()> {
    let LiveSearchOptions {
        top_n,
        query_expansion,
        feedback_expansion,
        query_log,
        ..
    } = options;
    let ui = TerminalUi::new();

    loop {
        ui.prompt()?;

        let mut query = String::new();
        let bytes_read = std::io::stdin()
            .read_line(&mut query)
            .context("failed to read from stdin")?;
        if bytes_read == 0 {
            ui.notice("bye");
            break;
        }

        let trimmed_query = query.trim();
        if matches!(trimmed_query, "exit" | "quit") {
            break;
        }
        if trimmed_query.is_empty() {
            println!();
            continue;
        }

        if changed() {
            engine.with_write(|index| tracker.refresh(index, &config))??;
        }
        let query = analyze_query(
            &config,
            &algo,
            trimmed_query,
            query_expansion,
            feedback_expansion,
        );
        let ranking = search_ranked(&engine, &algo, &query, top_n, feedback_expansion)?;

        if let Some(path) = &query_log {
            log_query(path, &query, &ranking, &algo, top_n)?;
        }

        match ranking {
            Some(ranking) => {
                print_results(&ranking, &ui);
                println!();
            }
            None => {
                ui.notice("no results found");
                println!();
            }
        }
    }

    Ok(())
}

fn analyze_query(
    config: &ReaperConfig,
    algo: &RankingAlgo,
    query: &str,
    query_expansion: bool,
    feedback_expansion: bool,
) -> AnalyzedQuery {
    if algo.needs_fielded_index() {
        AnalyzedQuery::new_code_search_with_expansion(
            query,
            config,
            QueryExpansionConfig {
                controlled: query_expansion,
                feedback: feedback_expansion,
            },
        )
    } else {
        AnalyzedQuery::new(query, config)
    }
}

fn search_ranked(
    engine: &SearchEngine,
    algo: &RankingAlgo,
    query: &AnalyzedQuery,
    top_n: usize,
    feedback_expansion: bool,
) -> Result<Option<Scored>> {
    if feedback_expansion {
        Ok(engine
            .with_read(|index| algo.rank_with_feedback(index, query, top_n, top_n.min(3), 6))?)
    } else {
        Ok(engine.search(algo, query, top_n)?)
    }
}

fn print_one_shot_results(ranking: &Option<Scored>) {
    let ui = TerminalUi::new();

    match ranking {
        Some(ranking) => print_results(ranking, &ui),
        None => ui.notice("no results found"),
    }
}

fn print_results(ranking: &Scored, ui: &TerminalUi) {
    for score in &ranking.0 {
        println!("{}", ui.format_score(score));
    }
}

struct TerminalUi {
    stdout_color: bool,
    stderr_color: bool,
}

impl TerminalUi {
    fn new() -> Self {
        let color_allowed = env::var_os("NO_COLOR").is_none();
        Self {
            stdout_color: color_allowed && std::io::stdout().is_terminal(),
            stderr_color: color_allowed && std::io::stderr().is_terminal(),
        }
    }

    fn status(&self, label: &str, message: &str) {
        let style = if label == "ready" {
            Style::GreenBold
        } else {
            Style::CyanBold
        };
        eprintln!(
            "{} {}",
            self.style_stderr(&format!("{label:<6}"), style),
            message
        );
    }

    fn notice(&self, message: &str) {
        println!(
            "{} {}",
            self.style_stdout(&format!("{:<6}", "notice"), Style::YellowBold),
            message
        );
    }

    fn detail(&self, message: &str) {
        eprintln!("       {}", self.style_stderr(message, Style::Dim));
    }

    fn prompt(&self) -> Result<()> {
        print!("{} ", self.style_stdout("query>", Style::CyanBold));
        std::io::stdout().flush().context("failed to flush prompt")
    }

    fn format_score(&self, score: &Score) -> String {
        format!(
            "{} {}",
            self.style_stdout(&score.doc_path.display().to_string(), Style::Path),
            self.style_stdout(&format!("score={:.6}", score.score), Style::Dim),
        )
    }

    fn style_stdout(&self, text: &str, style: Style) -> String {
        style.apply(text, self.stdout_color)
    }

    fn style_stderr(&self, text: &str, style: Style) -> String {
        style.apply(text, self.stderr_color)
    }
}

#[derive(Clone, Copy)]
enum Style {
    CyanBold,
    GreenBold,
    YellowBold,
    Dim,
    Path,
}

impl Style {
    fn apply(self, text: &str, enabled: bool) -> String {
        if !enabled {
            return text.to_string();
        }

        let code = match self {
            Style::CyanBold => "1;36",
            Style::GreenBold => "1;32",
            Style::YellowBold => "1;33",
            Style::Dim => "2",
            Style::Path => "36",
        };
        format!("\x1b[{code}m{text}\x1b[0m")
    }
}

fn log_query(
    path: &Path,
    query: &AnalyzedQuery,
    ranking: &Option<repo_reaper_ranking::Scored>,
    algo: &RankingAlgo,
    top_n: usize,
) -> Result<()> {
    let mut query_log = HashMap::new();

    query_log.insert("query".to_string(), query.to_string());
    query_log.insert("top_n".to_string(), top_n.to_string());

    match ranking {
        Some(ranking) => {
            query_log.insert("ranking".to_string(), format!("{ranking:?}"));
        }
        None => {
            query_log.insert("ranking".to_string(), String::new());
        }
    }

    query_log.insert("ranking_algo".to_string(), format!("{algo:?}"));
    query_log.insert(
        "timestamp".to_string(),
        Timestamp::now().strftime("%Y-%m-%d %H:%M:%S").to_string(),
    );

    let query_log = serde_json::to_string(&query_log).context("failed to serialize query log")?;

    let mut file = OpenOptions::new()
        .append(true)
        .create(true)
        .open(path)
        .context("failed to open query log file")?;

    writeln!(file, "{query_log}").context("failed to write query log")?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::human_bytes;

    #[test]
    fn human_bytes_formats_cache_sizes_for_status_lines() {
        assert_eq!(human_bytes(512), "512 B");
        assert_eq!(human_bytes(1536), "1.5 KiB");
        assert_eq!(human_bytes(2 * 1024 * 1024), "2.0 MiB");
        assert_eq!(human_bytes(2 * 1024 * 1024 * 1024), "2.0 GiB");
    }
}
