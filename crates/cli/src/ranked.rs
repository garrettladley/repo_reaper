use std::{
    borrow::Cow,
    io::{self, BufWriter, IsTerminal, Write},
    path::Path,
};

use anyhow::Result;
use repo_reaper_cache::prepare;
use repo_reaper_index::{FileSystemIndexCorpus, InvertedIndex};
use repo_reaper_passages::{Passage, PassageQuery};
use repo_reaper_query::AnalyzedQuery;
use repo_reaper_ranking::{
    RankingAlgo, Score, ScoreExplanation, feedback::expand_query_with_feedback,
};
use repo_reaper_rg_input::Scope;
use repo_reaper_tokenizer::{
    AnalyzerProfile, Config as ReaperConfig, FieldAnalyzer, n_gram_transform,
};
use repo_reaper_types::AnalyzerField;

use crate::{
    Args,
    live_search::{LiveSearchOptions, analyze_query},
    live_search_options,
};

#[derive(serde::Serialize)]
struct Hit<'a> {
    path: &'a Path,
    score: f64,
    #[serde(flatten)]
    excerpt: Option<Passage<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    scores: Option<&'a ScoreExplanation>,
}

pub(crate) fn analyzer(path: &Path, algo: &RankingAlgo) -> FieldAnalyzer {
    if algo.needs_fielded_index() {
        AnalyzerProfile::for_path(path).analyzer_for(AnalyzerField::Content)
    } else {
        FieldAnalyzer::Prose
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
    let scope = Scope::new(args.root())?;
    let options = live_search_options(args);
    let algo = &args.ranking_algorithm;
    let query = analyze_query(
        config,
        algo,
        text,
        options.query_expansion,
        options.feedback_expansion,
    );
    let supplied = crate::grep::read(args, &scope)?;
    let mut index = if args.stdin {
        InvertedIndex::from_parts(Default::default(), Default::default())
    } else {
        prepare_ranked_search(
            &scope,
            config,
            algo,
            &options,
            &query,
            args.rg_json.is_none(),
        )?
    };
    if let Some(matches) = &supplied {
        crate::grep::augment(matches, &mut index, args, config, &scope)?;
    }
    let query = effective_query(args, &index, &query);
    let plan = (!args.files).then(|| PassageQuery::new(&index, &query, config));
    let stdout = io::stdout();
    let terminal = stdout.is_terminal();
    let mut out = BufWriter::new(stdout.lock());
    let mut found = false;
    if args.json {
        out.write_all(b"[")?;
    }
    let mut emit = |score: &Score, scores: Option<&ScoreExplanation>| -> Result<()> {
        let path = &score.doc_path;
        let source;
        let excerpt = if let Some(query) = &plan {
            let field = analyzer(path, algo);
            let evidence = supplied
                .as_ref()
                .and_then(|matches| matches.get(path))
                .and_then(|blocks| crate::grep::best(query, blocks, field, args.lines));
            if args.stdin || evidence.is_some_and(|p| p.coverage > 0) {
                evidence
            } else {
                source = scope.read(path)?;
                query.select(&source, field, args.lines)
            }
        } else {
            None
        };
        let hit = Hit {
            path,
            score: score.score,
            scores,
            excerpt,
        };
        if args.json {
            if found {
                out.write_all(b",")?;
            }
            serde_json::to_writer(&mut out, &hit)?;
        } else {
            hit.write_text(&mut out, terminal)?;
        }
        found = true;
        Ok(())
    };
    if args.explain {
        if let Some(ranked) = algo.rank_with_explanations(&index, &query, args.top_n) {
            for item in ranked.results {
                emit(&item.score, Some(&item.explanation))?;
            }
        }
    } else if let Some(ranked) = algo.rank(&index, &query, args.top_n) {
        for score in ranked.0 {
            emit(&score, None)?;
        }
    }
    if args.json {
        out.write_all(b"]\n")?;
    }
    out.flush()?;
    Ok(found)
}

impl Hit<'_> {
    fn write_text(&self, out: &mut impl Write, terminal: bool) -> io::Result<()> {
        let path = self.path.to_string_lossy();
        if terminal && path.contains(char::is_control) {
            write!(out, "{}", path.escape_debug())?;
        } else {
            out.write_all(path.as_bytes())?;
        }
        if let Some(p) = self.excerpt {
            writeln!(out, ":{}-{}", p.start, p.end)?;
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
            writeln!(out, " score={:.6}", self.score)
        }
    }
}

#[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.prepare", skip_all, fields(cache = options.index_dir.is_some(), reindex = options.reindex)))]
fn prepare_ranked_search(
    scope: &Scope,
    config: &ReaperConfig,
    algo: &RankingAlgo,
    options: &LiveSearchOptions,
    query: &AnalyzedQuery,
    allow_projection: bool,
) -> Result<InvertedIndex> {
    let directory = scope.root();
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
        let terms = (allow_projection && local && !options.feedback_expansion).then(|| {
            query
                .terms()
                .map(|(term, _)| term)
                .chain(query.phrases().iter().flat_map(|p| p.terms.iter()))
                .collect()
        });
        return Ok(prepare(
            directory,
            Some(dir),
            config,
            layout,
            options.reindex,
            terms.as_ref(),
        )?
        .index);
    }

    // One-shot searches without persistence avoid computing content digests.
    let corpus = FileSystemIndexCorpus::new(directory, Some(scope.prefix()))
        .with_respect_gitignore(layout.respect_gitignore);
    Ok(if layout.fielded {
        InvertedIndex::from_corpus_fielded(&corpus, config).index
    } else {
        InvertedIndex::from_corpus(&corpus, |s| n_gram_transform(s, config)).index
    })
}
