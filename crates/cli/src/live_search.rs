use std::{
    collections::HashMap,
    fs::OpenOptions,
    io::{self, IsTerminal, Write},
    path::{Path, PathBuf},
    sync::mpsc::{Receiver, SyncSender, TryRecvError, sync_channel},
};

use anyhow::{Context, Result};
use jiff::Timestamp;
use notify::{Event, EventKind, RecursiveMode, Watcher};
use repo_reaper_cache::{CacheError, Layout, Tracker, prepare};
use repo_reaper_index::InvertedIndex;
use repo_reaper_query::{AnalyzedQuery, QueryExpansionConfig};
use repo_reaper_ranking::{RankingAlgo, Score, Scored};
use repo_reaper_tokenizer::Config as ReaperConfig;

use crate::Args;

pub(crate) fn run(args: &Args, config: &ReaperConfig) -> Result<()> {
    let root = args.root();
    let directory = root
        .canonicalize()
        .with_context(|| format!("invalid search root '{}'", root.display()))?;
    crate::root::check(&directory)?;
    let ui = TerminalUi::new(args.color);
    ui.status("index", &format!("{} preparing", directory.display()));

    // Watch before building so edits during the initial scan trigger a refresh.
    let (sender, changes) = sync_channel(1);
    let cache = nested_cache_dir(&directory, args.index_dir.as_deref())?;
    let mut watcher = notify::recommended_watcher(move |result| {
        signal_change(&sender, cache.as_deref(), result);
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
        args.index_dir.as_deref(),
        config,
        Layout {
            mode: args.ranking_algorithm.index_mode(),
            respect_gitignore: args.respect_gitignore,
        },
        args.reindex,
        None,
    )?;
    if let Some(dir) = &args.index_dir {
        ui.status(
            "cache",
            &format!(
                "{:?} ({})",
                loaded.status,
                file_size_label(&dir.join("ranked.rr"))
            ),
        );
    }
    ui.status(
        "ready",
        &format!("{} files indexed", loaded.index.num_docs()),
    );
    run_repl(
        args,
        config,
        loaded.index,
        loaded.tracker.context("missing refresh state")?,
        || needs_refresh(watching, &changes),
    )
}

// The watcher starts before prepare, which would otherwise create the cache
// too late to resolve its path. Never filter a parent of the search root.
fn nested_cache_dir(root: &Path, dir: Option<&Path>) -> Result<Option<PathBuf>, CacheError> {
    let Some(dir) = dir else { return Ok(None) };
    std::fs::create_dir_all(dir)?;
    let cache = dir.canonicalize()?;
    Ok((cache != root && cache.starts_with(root)).then_some(cache))
}

fn signal_change(sender: &SyncSender<()>, cache: Option<&Path>, result: notify::Result<Event>) {
    if let Ok(event) = result
        && !event.need_rescan()
        && (matches!(event.kind, EventKind::Access(_))
            || (!event.paths.is_empty()
                && cache.is_some_and(|dir| event.paths.iter().all(|p| p.starts_with(dir)))))
    {
        return;
    }
    // A full channel already signals a refresh. A disconnected REPL has exited.
    let _ = sender.try_send(());
}

fn needs_refresh(watching: bool, changes: &Receiver<()>) -> bool {
    // Only a connected, idle watcher lets us skip checking the filesystem.
    !watching || changes.try_recv() != Err(TryRecvError::Empty)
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
    args: &Args,
    config: &ReaperConfig,
    mut index: InvertedIndex,
    mut tracker: Tracker,
    changed: impl Fn() -> bool,
) -> Result<()> {
    let ui = TerminalUi::new(args.color);
    let algo = &args.ranking_algorithm;
    let top_n = args.top_n;

    loop {
        ui.prompt()?;

        let mut query = String::new();
        let bytes_read = std::io::stdin()
            .read_line(&mut query)
            .context("failed to read from stdin")?;
        if bytes_read == 0 {
            if ui.interactive {
                ui.notice("bye")?;
            }
            break;
        }

        let trimmed_query = query.trim();
        if matches!(trimmed_query, "exit" | "quit") {
            break;
        }
        if trimmed_query.is_empty() {
            continue;
        }

        if changed() {
            tracker.refresh(&mut index, config)?;
        }
        let query = analyze_query(
            config,
            algo,
            trimmed_query,
            args.query_expansion,
            args.feedback_expansion,
        );
        let ranking = if args.feedback_expansion {
            algo.rank_with_feedback(&index, &query, top_n, top_n.min(3), 6)
        } else {
            #[cfg(feature = "tracing")]
            let _span = tracing::info_span!("rr.search", top_n).entered();
            algo.rank(&index, &query, top_n)
        };

        if let Some(path) = &args.query_log {
            log_query(path, &query, &ranking, algo, top_n)?;
        }

        match ranking {
            Some(ranking) => {
                print_results(&ranking, &ui)?;
                writeln!(io::stdout())?;
            }
            None => {
                ui.notice("no results found")?;
                // Each answer still ends with a blank line, so a reader can tell where it ends.
                writeln!(io::stdout())?;
            }
        }
    }

    Ok(())
}

pub(crate) fn analyze_query(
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

fn print_results(ranking: &Scored, ui: &TerminalUi) -> io::Result<()> {
    let mut out = io::stdout().lock();
    for score in &ranking.0 {
        writeln!(out, "{}", ui.format_score(score))?;
    }
    Ok(())
}

/// Prompts and notices go to stderr, as in Python and sqlite3, so stdout holds only
/// results. The prompt appears only when a person is typing.
struct TerminalUi {
    stdout_color: bool,
    stderr_color: bool,
    interactive: bool,
}

impl TerminalUi {
    fn new(color: crate::ColorChoice) -> Self {
        Self {
            stdout_color: color.enabled(std::io::stdout().is_terminal()),
            stderr_color: color.enabled(std::io::stderr().is_terminal()),
            interactive: std::io::stdin().is_terminal(),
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

    fn notice(&self, message: &str) -> io::Result<()> {
        writeln!(
            io::stderr(),
            "{} {}",
            self.style_stderr(&format!("{:<6}", "notice"), Style::YellowBold),
            message
        )
    }

    fn detail(&self, message: &str) {
        eprintln!("       {}", self.style_stderr(message, Style::Dim));
    }

    fn prompt(&self) -> Result<()> {
        if !self.interactive {
            return Ok(());
        }
        let mut out = io::stderr().lock();
        write!(out, "{} ", self.style_stderr("query>", Style::CyanBold))?;
        out.flush().context("failed to flush prompt")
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
    use std::{path::Path, sync::mpsc::sync_channel};

    use notify::{
        Event, EventKind,
        event::{AccessKind, Flag},
    };

    use super::{human_bytes, needs_refresh, nested_cache_dir, signal_change};

    #[test]
    fn only_a_cache_inside_the_watch_root_filters_events() {
        let dir = tempfile::tempdir().unwrap();
        let parent = dir.path().canonicalize().unwrap();
        let root = parent.join("src");
        std::fs::create_dir(&root).unwrap();
        assert_eq!(nested_cache_dir(&root, Some(&parent)).unwrap(), None);

        let nested = root.join(".rr");
        assert_eq!(
            nested_cache_dir(&root, Some(&nested)).unwrap(),
            Some(nested)
        );
    }

    #[test]
    fn a_burst_needs_one_refresh_and_later_edits_queue_another() {
        let (sender, changes) = sync_channel(1);
        let edit = || signal_change(&sender, None, Ok(Event::new(EventKind::Any)));
        assert!(!needs_refresh(true, &changes));
        edit();
        edit();
        assert!(needs_refresh(true, &changes));
        assert!(!needs_refresh(true, &changes));

        edit();
        assert!(needs_refresh(true, &changes));
    }

    #[test]
    fn watcher_skips_reads_and_cache_writes_unless_a_rescan_is_required() {
        let (sender, changes) = sync_channel(1);
        let send = |result| signal_change(&sender, Some(Path::new("cache")), result);
        let access = Event::new(EventKind::Access(AccessKind::Read));
        let cached = Event::new(EventKind::Any).add_path("cache/ranked.rr".into());
        send(Ok(access));
        send(Ok(cached.clone()));
        assert!(!needs_refresh(true, &changes));

        send(Ok(cached.clone().add_path("src/file".into())));
        assert!(needs_refresh(true, &changes));
        send(Ok(cached.set_flag(Flag::Rescan)));
        assert!(needs_refresh(true, &changes));
        send(Ok(Event::new(EventKind::Any)));
        assert!(needs_refresh(true, &changes));
        send(Err(notify::Error::generic("watch failed")));
        assert!(needs_refresh(true, &changes));
    }

    #[test]
    fn unavailable_or_disconnected_watchers_require_a_check_on_every_query() {
        let (sender, changes) = sync_channel(1);
        assert!(needs_refresh(false, &changes));
        drop(sender);
        assert!(needs_refresh(true, &changes));
        assert!(needs_refresh(true, &changes));
    }

    #[test]
    fn human_bytes_formats_cache_sizes_for_status_lines() {
        assert_eq!(human_bytes(512), "512 B");
        assert_eq!(human_bytes(1536), "1.5 KiB");
        assert_eq!(human_bytes(2 * 1024 * 1024), "2.0 MiB");
        assert_eq!(human_bytes(2 * 1024 * 1024 * 1024), "2.0 GiB");
    }
}
