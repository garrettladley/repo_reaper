use std::{
    borrow::Cow,
    collections::HashSet,
    io::{self, BufWriter, IsTerminal, Write},
    path::Path,
};

use anyhow::Result;
use repo_reaper_cache::{Layout, Loaded, open_frozen, prepare};
use repo_reaper_corpus::FileSystemIndexCorpus;
use repo_reaper_index::InvertedIndex;
use repo_reaper_passages::{LineBudget, Passage, PassageQuery};
use repo_reaper_query::AnalyzedQuery;
use repo_reaper_ranking::{
    RankingAlgo, Score, ScoreExplanation, feedback::expand_query_with_feedback,
};
use repo_reaper_rg_input::{Matches, Scope};
use repo_reaper_tokenizer::{Config as ReaperConfig, FieldAnalyzer};
use repo_reaper_types::Term;

use crate::{Args, live_search::analyze_query};

#[derive(serde::Serialize)]
struct Hit<'a> {
    path: &'a Path,
    score: f64,
    #[serde(flatten)]
    excerpt: Option<Passage<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    scores: Option<&'a ScoreExplanation>,
}

pub(crate) fn analyzer(algo: &RankingAlgo) -> FieldAnalyzer {
    if algo.needs_fielded_index() {
        FieldAnalyzer::Code
    } else {
        FieldAnalyzer::Prose
    }
}

pub(crate) fn passage_plan<'a>(
    args: &Args,
    index: &InvertedIndex,
    query: &'a AnalyzedQuery,
    config: &'a ReaperConfig,
) -> PassageQuery<'a> {
    let plan = PassageQuery::new(index, query, config);
    if args.context_lines.is_some() {
        plan.with_focus_limit(repo_reaper_passages::DEFAULT_LINES.div_ceil(3))
    } else {
        plan
    }
}

pub(crate) fn effective_query<'a>(
    args: &Args,
    index: &InvertedIndex,
    query: &'a AnalyzedQuery,
) -> Cow<'a, AnalyzedQuery> {
    if args.feedback_expansion
        && let Some(seed) = args.ranking_algorithm.rank(index, query, args.top_n.min(3))
    {
        Cow::Owned(expand_query_with_feedback(index, query, &seed.0, 6))
    } else {
        Cow::Borrowed(query)
    }
}

pub(crate) fn run(args: &Args, config: &ReaperConfig, text: &str) -> Result<bool> {
    let query = analyze(args, config, text);
    let projection = if args.rg_json.is_none() {
        std::slice::from_ref(&query)
    } else {
        &[]
    };
    let session = Session::open(args, config, projection)?;
    let stdout = io::stdout();
    let terminal = stdout.is_terminal();
    let text = Text {
        terminal,
        color: args.color.enabled(terminal),
    };
    session.write(&query, &mut BufWriter::new(stdout.lock()), text)
}

fn analyze(args: &Args, config: &ReaperConfig, text: &str) -> AnalyzedQuery {
    let mut query = analyze_query(
        config,
        &args.ranking_algorithm,
        text,
        args.query_expansion,
        args.feedback_expansion,
    );
    if args.stdin {
        query.restrict_to_explicit_phrases();
    }
    query
}

fn lookup_terms(query: &AnalyzedQuery) -> impl Iterator<Item = &Term> {
    query
        .terms()
        .map(|(term, _)| term)
        .chain(query.phrases().iter().flat_map(|p| p.terms.iter()))
}

pub(crate) fn field_terms<'q>(
    algo: &RankingAlgo,
    feedback: bool,
    queries: impl IntoIterator<Item = &'q AnalyzedQuery>,
) -> Option<HashSet<&'q str>> {
    if !algo.needs_fielded_index() || feedback {
        return None;
    }
    let mut queries = queries.into_iter().peekable();
    queries.peek()?;
    Some(
        queries
            .flat_map(lookup_terms)
            .map(|term| term.0.as_str())
            .collect(),
    )
}

/// A batch is a stream over a fixed checkout. Open the index only
/// after the first valid query. Flush before waiting for the next request.
pub(crate) fn batch(args: &Args, config: &ReaperConfig) -> Result<()> {
    let mut out = BufWriter::new(io::stdout().lock());
    let mut input = io::stdin().lock();
    let mut consumed = 0;
    if args.index_dir.is_none()
        && args.ranking_algorithm.needs_fielded_index()
        && !args.feedback_expansion
    {
        let group = crate::batch::ready(&mut input)?;
        if !group.is_empty() {
            let queries: Vec<_> = group
                .iter()
                .map(|text| analyze(args, config, text))
                .collect();
            let batch = Session::open(args, config, &queries)?;
            consumed = queries.len();
            #[cfg(feature = "tracing")]
            tracing::info!(queries = consumed, "projected buffered batch");
            for query in &queries {
                batch.write(query, &mut out, Text::default())?;
            }
        }
    }
    // A later record needs an unrestricted session. This also covers a
    // regular file growing after the length check.
    let mut session: Option<Session<'_>> = None;
    crate::batch::requests(input, consumed, |text| {
        let query = analyze(args, config, text);
        let current = match session.as_mut() {
            Some(current) => {
                // A corrupt block may first be encountered on a later request.
                // Rebuild before ranking instead of treating it as a miss.
                if let Err(err) = current.loaded.include(lookup_terms(&query)) {
                    if args.frozen_index {
                        return Err(err.into());
                    }
                    current.loaded =
                        prepare_ranked_search(&current.scope, config, args, &[], true)?;
                }
                current
            }
            // A stored index can page in more terms later. An in-memory
            // batch must be ready for any subsequent query.
            None => session.insert(Session::open(
                args,
                config,
                if args.index_dir.is_some() {
                    std::slice::from_ref(&query)
                } else {
                    &[]
                },
            )?),
        };
        current.write(&query, &mut out, Text::default())?;
        Ok(())
    })
}

struct Session<'a> {
    args: &'a Args,
    config: &'a ReaperConfig,
    scope: Scope,
    loaded: Loaded,
    supplied: Option<Matches>,
}

impl<'a> Session<'a> {
    fn open(
        args: &'a Args,
        config: &'a ReaperConfig,
        projection: &[AnalyzedQuery],
    ) -> Result<Self> {
        let scope = Scope::new(args.root())?;
        let supplied = crate::grep::read(args, &scope)?;
        let mut loaded = if args.paths0 {
            let selected =
                field_terms(&args.ranking_algorithm, args.feedback_expansion, projection);
            Loaded::uncached(repo_reaper_rg_input::try_load_paths(
                io::stdin().lock(),
                &scope,
                |paths, scope| {
                    InvertedIndex::try_from_paths(
                        paths,
                        |path| scope.read(path),
                        config,
                        args.ranking_algorithm.index_mode(),
                        selected.as_ref(),
                    )
                },
            )?)
        } else if args.stdin {
            Loaded::uncached(InvertedIndex::from_parts(
                Default::default(),
                Default::default(),
            ))
        } else {
            prepare_ranked_search(&scope, config, args, projection, args.reindex)?
        };
        if let Some(matches) = &supplied {
            let selected =
                field_terms(&args.ranking_algorithm, args.feedback_expansion, projection);
            crate::grep::augment(
                matches,
                &mut loaded.index,
                args,
                config,
                &scope,
                selected.as_ref(),
            )?;
        }
        Ok(Self {
            args,
            config,
            scope,
            loaded,
            supplied,
        })
    }

    fn write(&self, query: &AnalyzedQuery, out: &mut impl Write, text: Text) -> Result<bool> {
        if self.args.frozen_index && !self.args.files && (self.args.json || self.args.batch) {
            // Emit one complete array only after checking all requested excerpts.
            let mut answer = Vec::new();
            let found = self.emit(query, &mut answer, text)?;
            out.write_all(&answer)?;
            out.flush()?;
            return Ok(found);
        }
        self.emit(query, out, text)
    }

    fn emit(&self, query: &AnalyzedQuery, out: &mut impl Write, text: Text) -> Result<bool> {
        let Self {
            args,
            config,
            scope,
            loaded,
            supplied,
        } = self;
        let index = &loaded.index;
        let algo = &args.ranking_algorithm;
        let query = effective_query(args, index, query);
        let plan = (!args.files).then(|| passage_plan(args, index, &query, config));
        let mut found = false;
        if args.json || args.batch {
            out.write_all(b"[")?;
        }
        let mut emit = |score: &Score,
                        scores: Option<&ScoreExplanation>,
                        budget: &mut LineBudget|
         -> Result<()> {
            let lines = budget.limit();
            let path = &score.doc_path;
            let source;
            let excerpt = if let Some(query) = plan.as_ref().filter(|_| lines > 0) {
                let field = analyzer(algo);
                let evidence = supplied
                    .as_ref()
                    .and_then(|matches| matches.get(path))
                    .and_then(|blocks| crate::grep::best(query, path, blocks, field, lines));
                if args.stdin || evidence.is_some_and(|p| p.coverage > 0) {
                    evidence
                } else {
                    source = scope.read(path)?;
                    loaded.verify_source(path, &source)?;
                    query.select_in(path, 1, &source, field, lines)
                }
            } else {
                None
            };
            budget.consume(excerpt.as_ref().map_or(0, Passage::lines));
            let hit = Hit {
                path,
                score: score.score,
                scores,
                excerpt,
            };
            if args.json || args.batch {
                if found {
                    out.write_all(b",")?;
                }
                serde_json::to_writer(&mut *out, &hit)?;
            } else {
                hit.write_text(out, text)?;
            }
            found = true;
            Ok(())
        };
        if args.explain {
            if let Some(ranked) = algo.rank_with_explanations(index, &query, args.top_n) {
                let mut budget = args.line_budget(ranked.results.len());
                for item in ranked.results {
                    emit(&item.score, Some(&item.explanation), &mut budget)?;
                }
            }
        } else if let Some(ranked) = algo.rank(index, &query, args.top_n) {
            let mut budget = args.line_budget(ranked.0.len());
            for score in ranked.0 {
                emit(&score, None, &mut budget)?;
            }
        }
        if args.json || args.batch {
            out.write_all(b"]\n")?;
        }
        out.flush()?;
        Ok(found)
    }
}

/// How text hits are printed. JSON ignores it.
#[derive(Clone, Copy, Default)]
struct Text {
    /// Escape control characters, which a terminal would interpret.
    terminal: bool,
    color: bool,
}

pub(crate) const PATH_COLOR: &str = "\x1b[35m";
pub(crate) const LOCATION_COLOR: &str = "\x1b[32m";
pub(crate) const DIM: &str = "\x1b[2m";
pub(crate) const MATCH_COLOR: &str = "\x1b[1;31m";
pub(crate) const RESET: &str = "\x1b[0m";

impl Hit<'_> {
    fn write_text(&self, out: &mut impl Write, text: Text) -> io::Result<()> {
        let Text { terminal, color } = text;
        let (path_on, location_on, dim_on, off) = if color {
            (PATH_COLOR, LOCATION_COLOR, DIM, RESET)
        } else {
            ("", "", "", "")
        };
        let path = self.path.to_string_lossy();
        out.write_all(path_on.as_bytes())?;
        if terminal && path.contains(char::is_control) {
            write!(out, "{}", path.escape_debug())?;
        } else {
            out.write_all(path.as_bytes())?;
        }
        out.write_all(off.as_bytes())?;
        if let Some(p) = self.excerpt {
            writeln!(out, ":{location_on}{}-{}{off}", p.start, p.end)?;
            if terminal
                && p.content
                    .contains(|c: char| c.is_control() && !matches!(c, '\n' | '\t'))
            {
                for c in p.content.chars() {
                    if c.is_control() && !matches!(c, '\n' | '\t') {
                        write!(out, "{}", c.escape_debug())?;
                    } else {
                        write!(out, "{c}")?;
                    }
                }
            } else {
                out.write_all(p.content.as_bytes())?;
            }
            if !p.content.ends_with('\n') {
                writeln!(out)?;
            }
            writeln!(out)
        } else {
            writeln!(out, " {dim_on}score={:.6}{off}", self.score)
        }
    }
}

#[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.prepare", skip_all, fields(cache = args.index_dir.is_some(), reindex, frozen = args.frozen_index)))]
fn prepare_ranked_search(
    scope: &Scope,
    config: &ReaperConfig,
    args: &Args,
    projection: &[AnalyzedQuery],
    reindex: bool,
) -> Result<Loaded> {
    let directory = scope.root();
    // A frozen index is used without walking the root.
    if !args.frozen_index {
        crate::root::check(directory)?;
    }
    let algo = &args.ranking_algorithm;
    let layout = Layout {
        mode: algo.index_mode(),
        respect_gitignore: args.respect_gitignore,
    };
    if let Some(dir) = &args.index_dir {
        let local = matches!(
            algo,
            RankingAlgo::Code
                | RankingAlgo::BM25(_)
                | RankingAlgo::BM25F(_)
                | RankingAlgo::BM25Proximity(_, _)
                | RankingAlgo::TFIDF
        );
        let terms = (!projection.is_empty() && local && !args.feedback_expansion)
            .then(|| projection.iter().flat_map(lookup_terms).collect());
        if args.frozen_index {
            return Ok(open_frozen(directory, dir, config, layout, terms.as_ref())?);
        }
        let mut loaded = prepare(
            directory,
            Some(dir),
            config,
            layout,
            reindex,
            terms.as_ref(),
        )?;
        loaded.tracker = None;
        return Ok(loaded);
    }

    // One-shot searches without persistence avoid computing content digests.
    let corpus = FileSystemIndexCorpus::new(directory, Some(scope.prefix()))
        .with_respect_gitignore(layout.respect_gitignore);
    let selected = field_terms(algo, args.feedback_expansion, projection);
    Ok(Loaded::uncached(
        InvertedIndex::with_terms(&corpus, config, layout.mode, selected.as_ref()).index,
    ))
}
