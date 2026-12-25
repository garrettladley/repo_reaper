//! Evaluate a fixed sequence of searches. Score a file at most once per
//! request. Gold files and lines are consulted only after each retrieval.

use std::{collections::HashSet, path::Path};

use anyhow::{Result, bail, ensure};
use regex::Regex;
use repo_reaper_core::{
    OneIndexed,
    config::Config,
    evaluation::Rank,
    passages::{DEFAULT_LINES, PassageQuery},
    query::AnalyzedQuery,
    ranking::RankingAlgo,
    regex_search::signature_admits,
    tokenizer::FieldAnalyzer,
};
use serde::Serialize;

use crate::search::{Run, verified_rank};

#[derive(Serialize)]
pub struct Action<'a> {
    mode: &'a str,
    issued: bool,
    files: usize,
    first_relevant: Option<Rank>,
    precision: f64,
    recall: f64,
    f1: f64,
    cumulative_recall: f64,
    cumulative_span_recall: f64,
    cumulative_focus_recall: f64,
    distinct_files_seen: usize,
}

struct Hit<'a> {
    visible: &'a str,
    focus: Option<OneIndexed>,
    file: usize,
    lines: Option<(OneIndexed, OneIndexed)>,
}

fn ranked<'a>(run: &Run<'a>, text: &str, config: &Config, k: usize) -> Result<Vec<Hit<'a>>> {
    let query = AnalyzedQuery::new_code_search(text, config);
    let results = verified_rank(&run.index, &run.index, &RankingAlgo::Code, &query, k)?;
    let plan = PassageQuery::new(&run.index, &query, config);
    Ok(results
        .iter()
        .map(|row| {
            let id = run
                .input
                .files
                .iter()
                .position(|f| Path::new(&f.path) == row.doc_path)
                .expect("ranked path");
            let f = &run.input.files[id];
            let excerpt = plan.select_in(
                &row.doc_path,
                OneIndexed::MIN,
                &f.content,
                FieldAnalyzer::Code,
                DEFAULT_LINES,
            );
            // A separate one-line localization score prevents a long excerpt
            // from earning precise credit by covering the entire file.
            let focus = plan
                .select_in(
                    &row.doc_path,
                    OneIndexed::MIN,
                    &f.content,
                    FieldAnalyzer::Code,
                    1,
                )
                .map(|s| s.start);
            Hit {
                file: id,
                lines: excerpt.map(|s| (s.start, s.end)),
                visible: excerpt.map_or("", |s| s.content),
                focus,
            }
        })
        .collect())
}

fn scan<'a>(run: &Run<'a>, pattern: &str, k: usize) -> Result<Vec<Hit<'a>>> {
    let re = Regex::new(pattern)?;
    let mut hits = Vec::new();
    for (file, entry) in run.input.files.iter().enumerate() {
        if let Some(found) = re.find(&entry.content) {
            ensure!(
                signature_admits(pattern, &entry.content),
                "agent regex filter false negative"
            );
            let start = OneIndexed::from_zero_indexed(
                entry.content[..found.start()]
                    .bytes()
                    .filter(|&b| b == b'\n')
                    .count(),
            );
            let extra = found.as_str().bytes().filter(|&b| b == b'\n').count();
            let end = start.checked_add(extra).expect("match fits in the source");
            // Simulate a command that prints the first matching source line
            // in each result, in addition to the relative path.
            let left = entry.content[..found.start()]
                .rfind('\n')
                .map_or(0, |i| i + 1);
            let right = entry.content[found.end()..]
                .find('\n')
                .map_or(entry.content.len(), |i| found.end() + i);
            hits.push(Hit {
                file,
                visible: &entry.content[left..right],
                focus: Some(start),
                lines: Some((start, end)),
            });
        }
    }
    hits.sort_unstable_by_key(|h| &run.input.files[h.file].path);
    hits.truncate(k);
    Ok(hits)
}

/// Require the complete name, so an unrelated prefixed or suffixed
/// distractor does not unlock a probe.
fn exposed(text: &str, name: &str) -> bool {
    let word = |c: char| c == '_' || c.is_alphanumeric();
    text.match_indices(name).any(|(at, _)| {
        !text[..at].chars().next_back().is_some_and(word)
            && !text[at + name.len()..].chars().next().is_some_and(word)
    })
}

pub fn replay<'a>(run: &Run<'a>, config: &Config, k: usize) -> Result<Vec<Action<'a>>> {
    let input = run.input;
    let mut seen = HashSet::new();
    let mut covered = HashSet::new();
    let mut focused = HashSet::new();
    let mut unknown: HashSet<&str> = input
        .steps
        .iter()
        .flat_map(|s| s.requires.iter().map(String::as_str))
        .filter(|name| !exposed(&input.query, name))
        .collect();
    let mut actions = Vec::new();
    for step in &input.steps {
        let issued = step
            .requires
            .iter()
            .all(|name| !unknown.contains(name.as_str()));
        let rows = if !issued {
            Vec::new()
        } else {
            match step.mode.as_str() {
                "ranked" => ranked(run, &step.query, config, k)?,
                "regex" => scan(run, &step.query, k)?,
                "literal" => scan(run, &regex::escape(&step.query), k)?,
                other => bail!("invalid action {other:?}"),
            }
        };
        let mut relevant = 0;
        let mut first = None;
        for (i, row) in rows.iter().enumerate() {
            seen.insert(row.file);
            unknown.retain(|name| {
                !exposed(&input.files[row.file].path, name) && !exposed(row.visible, name)
            });
            if input.targets.contains(&row.file) {
                first.get_or_insert(Rank::from_zero_indexed(i));
                relevant += 1;
            }
            if let Some((start, end)) = row.lines {
                for (j, span) in input.fixes.iter().enumerate() {
                    if span.file != row.file {
                        continue;
                    }
                    if row
                        .focus
                        .is_some_and(|at| (span.start..=span.end).contains(&at))
                    {
                        focused.insert(j);
                    }
                    if start <= span.end && end >= span.start {
                        covered.insert(j);
                    }
                }
            }
        }
        let labels = input.targets.len() as f64;
        let discovered = input.targets.iter().filter(|id| seen.contains(*id)).count();
        actions.push(Action {
            mode: &step.mode,
            issued,
            files: rows.len(),
            first_relevant: first,
            precision: relevant as f64 / rows.len().max(1) as f64,
            recall: relevant as f64 / labels,
            f1: 2.0 * relevant as f64 / (rows.len() as f64 + labels),
            cumulative_recall: discovered as f64 / labels,
            cumulative_span_recall: covered.len() as f64 / input.fixes.len() as f64,
            cumulative_focus_recall: focused.len() as f64 / input.fixes.len() as f64,
            distinct_files_seen: seen.len(),
        });
    }
    Ok(actions)
}
