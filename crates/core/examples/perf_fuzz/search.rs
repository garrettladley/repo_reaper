//! Run the production analyzers, index, scorers, planner and passage selector
//! with the filesystem removed from measurements.

use std::{collections::HashSet, hint::black_box, path::Path};

use anyhow::{Result, ensure};
use regex::Regex;
use repo_reaper_core::{
    OneIndexed,
    config::Config,
    evaluation::Rank,
    index::{IndexCorpus, IndexCorpusDocument, IndexCorpusScan, IndexMode, InvertedIndex},
    passages::{DEFAULT_LINES, PassageQuery},
    query::{AnalyzedQuery, suggest_literals},
    ranking::{RankingAlgo, RankingAlgorithm, Score},
    regex_search::{plan_pattern, signature_admits},
    tokenizer::FieldAnalyzer,
};
use repo_reaper_workload::synthetic::File;

use crate::{
    Input,
    timing::{Settings, Timing},
};

impl IndexCorpus for Input {
    fn scan(&self) -> IndexCorpusScan {
        IndexCorpusScan {
            documents: self.files.iter().map(document).collect(),
            skipped_documents: Vec::new(),
        }
    }
}

fn document(file: &File) -> IndexCorpusDocument {
    IndexCorpusDocument {
        path: file.path.as_str().into(),
        content: file.content.clone(),
        file_size_bytes: file.content.len() as u64,
    }
}

fn projection(query: &AnalyzedQuery) -> HashSet<&str> {
    query
        .terms()
        .map(|(t, _)| t.0.as_str())
        .chain(
            query
                .phrases()
                .iter()
                .flat_map(|p| p.terms.iter().map(|t| t.0.as_str())),
        )
        .collect()
}

pub fn verified_rank(
    index: &InvertedIndex,
    projected: &InvertedIndex,
    ranker: &RankingAlgo,
    query: &AnalyzedQuery,
    k: usize,
) -> Result<Vec<Score>> {
    let mut expected = ranker.score(index, query).0;
    for row in &mut expected {
        let id = index.doc_id(&row.doc_path).expect("scored path");
        row.score += index
            .document(id)
            .expect("scored file")
            .quality_signals
            .prior_score();
    }
    expected.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.doc_path.cmp(&b.doc_path))
    });
    expected.truncate(k);
    let actual = ranker
        .rank(projected, query, k)
        .map(|rows| rows.0)
        .unwrap_or_default();
    ensure!(
        actual.len() == expected.len(),
        "{ranker:?} returned a different number of hits"
    );
    for (a, b) in actual.iter().zip(&expected) {
        ensure!(
            a.doc_path == b.doc_path && a.score.to_bits() == b.score.to_bits(),
            "score or order changed for {ranker:?}, got {a:?}, expected {b:?}"
        );
    }
    Ok(actual)
}

pub struct Run<'a> {
    pub input: &'a Input,
    pub index: InvertedIndex,
    pub query: AnalyzedQuery,
    regex: Regex,
    pub bytes: usize,
    pub ranked: Vec<Score>,
    pub matches: usize,
}

impl<'a> Run<'a> {
    pub fn prepare(input: &'a Input, config: &Config, mode: IndexMode, k: usize) -> Result<Self> {
        let bytes = input.files.iter().map(|file| file.content.len()).sum();
        ensure!(
            bytes != 0 && !input.files.is_empty(),
            "empty source fixture"
        );
        let re = Regex::new(&input.regex)?;
        let mut matches = 0;
        for (i, file) in input.files.iter().enumerate() {
            if !input.literal.is_empty() {
                ensure!(
                    file.content.contains(&input.literal) == input.targets.contains(&i),
                    "incorrect literal label for {}",
                    file.path
                );
            }
            let n = re.find_iter(&file.content).count();
            ensure!(
                n == 0 || signature_admits(&input.regex, &file.content),
                "lost regex match in {}",
                file.path
            );
            matches += n;
        }
        let query = AnalyzedQuery::new_code_search(&input.query, config);
        let index = InvertedIndex::with_mode(input, config, mode).index;
        ensure!(
            index.num_docs() == input.files.len(),
            "duplicate or dropped file"
        );
        let selected =
            InvertedIndex::with_terms(input, config, mode, Some(&projection(&query))).index;
        let ranked = verified_rank(&index, &selected, &RankingAlgo::Code, &query, k)?;
        verified_rank(&index, &selected, &proximity(), &query, k)?;
        Ok(Self {
            input,
            index,
            query,
            regex: re,
            bytes,
            ranked,
            matches,
        })
    }

    /// Relevance proxy for IR only. The natural-language query can differ
    /// from the literal that defines the labels.
    pub fn literal_ranks(&self) -> Vec<Rank> {
        self.ranked
            .iter()
            .enumerate()
            .filter_map(|(i, row)| {
                self.input
                    .targets
                    .iter()
                    .any(|&j| Path::new(&self.input.files[j].path) == row.doc_path)
                    .then_some(Rank::from_zero_indexed(i))
            })
            .collect()
    }

    fn passages(&self, config: &Config) {
        let plan = PassageQuery::new(&self.index, &self.query, config);
        for file in &self.input.files {
            black_box(plan.select_in(
                Path::new(&file.path),
                OneIndexed::MIN,
                &file.content,
                FieldAnalyzer::Code,
                DEFAULT_LINES,
            ));
        }
    }

    fn regex_hits(&self) -> usize {
        self.input
            .files
            .iter()
            .map(|f| self.regex.find_iter(&f.content).count())
            .sum()
    }
}

fn proximity() -> RankingAlgo {
    RankingAlgo::BM25Proximity(Default::default(), Default::default())
}

pub fn measure(
    [mut a, mut b]: [Run<'_>; 2],
    config: &Config,
    mode: IndexMode,
    k: usize,
    settings: Settings,
    deep: bool,
) -> Vec<Timing> {
    let corpus = [a.bytes, b.bytes];
    let query = [a.input.query.len(), b.input.query.len()];
    let pattern = [a.input.regex.len(), b.input.regex.len()];
    let workload = [a.bytes + query[0], b.bytes + query[1]];
    let left = projection(&a.query);
    let right = projection(&b.query);
    let code = RankingAlgo::Code;
    let pair = proximity();
    let mut timings = vec![
        settings.time(
            "analyze",
            query,
            || AnalyzedQuery::new_code_search(&a.input.query, config),
            || AnalyzedQuery::new_code_search(&b.input.query, config),
        ),
        settings.time(
            "suggest",
            query,
            || suggest_literals(&a.input.query, config, 8),
            || suggest_literals(&b.input.query, config, 8),
        ),
        settings.time(
            "project",
            workload,
            || InvertedIndex::with_terms(a.input, config, mode, Some(&left)),
            || InvertedIndex::with_terms(b.input, config, mode, Some(&right)),
        ),
        settings.time(
            "rank",
            workload,
            || code.rank(&a.index, &a.query, k),
            || code.rank(&b.index, &b.query, k),
        ),
        settings.time(
            "proximity",
            workload,
            || pair.rank(&a.index, &a.query, k),
            || pair.rank(&b.index, &b.query, k),
        ),
        settings.time(
            "passages",
            workload,
            || a.passages(config),
            || b.passages(config),
        ),
        settings.time(
            "plan",
            pattern,
            || plan_pattern(&a.input.regex),
            || plan_pattern(&b.input.regex),
        ),
        settings.time("regex", corpus, || a.regex_hits(), || b.regex_hits()),
    ];
    if deep {
        timings.extend([
            settings.time(
                "build",
                corpus,
                || InvertedIndex::with_mode(a.input, config, mode),
                || InvertedIndex::with_mode(b.input, config, mode),
            ),
            settings.time(
                "feedback",
                workload,
                || code.rank_with_feedback(&a.index, &a.query, k, 3, 4),
                || code.rank_with_feedback(&b.index, &b.query, k, 3, 4),
            ),
            settings.time(
                "replace",
                corpus,
                || {
                    a.index
                        .replace_batch(&[], vec![document(&a.input.files[0])], config, mode)
                },
                || {
                    b.index
                        .replace_batch(&[], vec![document(&b.input.files[0])], config, mode)
                },
            ),
        ]);
    }
    timings
}
