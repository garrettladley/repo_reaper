use std::{
    fs::{self, File},
    io::{self, BufWriter, Write},
    path::Path,
    process::Command as ProcessCommand,
};

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use rayon::iter::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};
use repo_reaper_corpus::FileSystemIndexCorpus;
use repo_reaper_evaluation::{
    Evaluation, EvaluationCorpus, EvaluationData, EvaluationReport, RawEvaluationData, TestSet,
    dataset::Relevance,
    features::{JsonlFeatureSink, export_evaluation_features_to_sink},
    metrics::{GroundednessResult, TestQuery, TokenEfficiencyEvaluation},
};
use repo_reaper_index::InvertedIndex;
use repo_reaper_one_indexed::OneIndexed;
use repo_reaper_query::QueryExpansionConfig;
use repo_reaper_ranking::RankingAlgo;
use repo_reaper_tokenizer::Config as ReaperConfig;

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(crate) enum EvalOutputFormat {
    Pretty,
    Json,
}

#[derive(Debug, serde::Serialize)]
struct EvaluationComparison {
    file_retrieval: FileRetrievalComparison,
    evidence: EvidenceComparison,
}

#[derive(Debug, serde::Serialize)]
struct FileRetrievalComparison {
    aggregate: EvaluationDelta,
    queries: Vec<QueryEvaluationDelta>,
    regressions: Vec<MetricRegression>,
}

#[derive(Debug, serde::Serialize)]
struct QueryEvaluationDelta {
    query: String,
    metrics: EvaluationDelta,
}

#[derive(Debug, serde::Serialize)]
struct EvaluationDelta {
    precision_at_k: MetricDelta,
    recall_at_k: MetricDelta,
    f1_at_k: Option<MetricDelta>,
    mean_average_precision: MetricDelta,
    mean_reciprocal_rank: MetricDelta,
    normalized_discounted_cumulative_gain: MetricDelta,
}

#[derive(Debug, serde::Serialize)]
struct MetricDelta {
    baseline: f64,
    current: f64,
    delta: f64,
}

#[derive(Debug, serde::Serialize)]
struct MetricRegression {
    scope: String,
    metric: String,
    delta: f64,
}

#[derive(Debug, serde::Serialize)]
struct EvidenceComparison {
    status: String,
    baseline_queries_with_evidence: usize,
    current_queries_with_evidence: usize,
    baseline_total_evidence_spans: usize,
    current_total_evidence_spans: usize,
    token_efficiency: TokenEfficiencyComparison,
}

#[derive(Debug, serde::Serialize)]
struct TokenEfficiencyComparison {
    baseline_returned_bytes: usize,
    current_returned_bytes: usize,
    baseline_estimated_returned_tokens: usize,
    current_estimated_returned_tokens: usize,
    baseline_relevant_evidence_bytes: usize,
    current_relevant_evidence_bytes: usize,
    baseline_evidence_density: f64,
    current_evidence_density: f64,
}

pub(crate) fn evaluate(data: &Path, args: &crate::Args, config: &ReaperConfig) -> Result<()> {
    if args.eval_passages && !matches!(args.eval_format, EvalOutputFormat::Json) {
        bail!("--eval-passages requires --eval-format json");
    }
    let file_content = fs::read_to_string(data)
        .with_context(|| format!("failed to read evaluation data from {}", data.display()))?;

    let raw_evaluation_data: RawEvaluationData = serde_json::from_str(&file_content)
        .context("failed to deserialize evaluation JSON data")?;

    let evaluation_data = EvaluationData::parse_with_options(
        raw_evaluation_data,
        config,
        args.ranking_algorithm.needs_fielded_index(),
        QueryExpansionConfig {
            controlled: args.query_expansion,
            feedback: args.feedback_expansion,
        },
    )
    .context("failed to parse evaluation data")?;

    let index_root = match &evaluation_data.corpus {
        EvaluationCorpus::Tree { root } => root.clone(),
        EvaluationCorpus::Git { repo, commit, root } => {
            let path = args.eval_workdir.clone();
            prepare_git_eval_workdir(&path, args.fresh)?;

            let clone_output = ProcessCommand::new("git")
                .arg("clone")
                .arg(repo)
                .arg(&path)
                .output()
                .context("failed to execute git clone")?;

            ensure_command_succeeded("git clone", clone_output)?;

            let checkout_output = ProcessCommand::new("git")
                .arg("checkout")
                .arg(commit)
                .current_dir(&path)
                .output()
                .context("failed to execute git checkout")?;

            ensure_command_succeeded("git checkout", checkout_output)?;

            path.join(root)
        }
    };

    crate::root::check(&index_root)?;

    let terms = crate::ranked::field_terms(
        &args.ranking_algorithm,
        args.feedback_expansion,
        evaluation_data
            .examples
            .iter()
            .map(|example| &example.query),
    );
    let corpus = FileSystemIndexCorpus::new(&index_root, Some(&index_root))
        .with_respect_gitignore(args.respect_gitignore);
    let build = InvertedIndex::with_terms(
        &corpus,
        config,
        args.ranking_algorithm.index_mode(),
        terms.as_ref(),
    );
    let coverage = CorpusCoverage {
        indexed_documents: build.report.indexed_document_count,
        skipped_documents: build.report.skipped_document_count(),
        respect_gitignore: args.respect_gitignore,
    };
    drop(build.report);
    let inverted_index = build.index;

    let queries = evaluation_data
        .examples
        .par_iter()
        .map(|example| {
            let mut relevant_docs: Vec<_> = example
                .results
                .iter()
                .filter_map(|result| match &result.relevance {
                    Relevance::Relevant(rank) => Some((result.path.clone(), *rank)),
                    Relevance::NonRelevant => None,
                })
                .collect();

            relevant_docs.sort_by_key(|a| a.1);
            let groundedness_results = example
                .results
                .iter()
                .map(|result| GroundednessResult {
                    path: result.path.clone(),
                    relevant: matches!(&result.relevance, Relevance::Relevant(_)),
                    evidence: result.evidence.clone(),
                })
                .collect();

            TestQuery {
                query: example.query.clone(),
                query_shape: example.query_shape,
                relevant_docs: relevant_docs
                    .par_iter()
                    .map(|(path, _)| path.clone())
                    .collect::<Vec<_>>(),
                groundedness_results,
                evidence_span_count: example
                    .results
                    .iter()
                    .map(|result| result.evidence.len())
                    .sum(),
            }
        })
        .collect();

    let evaluation_report = TestSet {
        ranking_algorithm: args.ranking_algorithm.clone(),
        queries,
        feedback_expansion: args.feedback_expansion,
    }
    .evaluate_report(&inverted_index, args.top_n);

    if let Some(path) = &args.export_features {
        let file = File::create(path)
            .with_context(|| format!("failed to create feature export at {}", path.display()))?;
        write_feature_export(
            file,
            &inverted_index,
            &args.ranking_algorithm,
            &evaluation_data,
            args.top_n,
        )
        .with_context(|| format!("failed to write feature export at {}", path.display()))?;
    }

    if let Some(baseline_path) = &args.eval_compare {
        let baseline = read_evaluation_baseline(baseline_path)?;
        let mut comparison = compare_evaluation_reports(&baseline, &evaluation_report);
        comparison.file_retrieval.regressions =
            collect_regressions(&comparison, args.eval_regression_threshold);

        let mut out = io::stdout().lock();
        let printed = match args.eval_format {
            EvalOutputFormat::Pretty => print_evaluation_comparison(&mut out, &comparison),
            EvalOutputFormat::Json => {
                let json = serde_json::to_string_pretty(&comparison)
                    .context("failed to serialize evaluation comparison")?;
                writeln!(out, "{json}")
            }
        };

        // A broken pipe on stdout must not hide a failed regression check.
        if !comparison.file_retrieval.regressions.is_empty() {
            bail!(
                "evaluation regressed beyond threshold {}: {}",
                args.eval_regression_threshold,
                comparison
                    .file_retrieval
                    .regressions
                    .iter()
                    .map(|regression| format!(
                        "{} {} ({:+.4})",
                        regression.scope, regression.metric, regression.delta
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }

        return Ok(printed?);
    }

    let mut json_report = JsonReport {
        report: &evaluation_report,
        corpus: coverage,
        passages: None,
    };
    let mut out = io::stdout().lock();
    match args.eval_format {
        EvalOutputFormat::Pretty => print_pretty_evaluation(&mut out, &evaluation_report)?,
        EvalOutputFormat::Json if args.eval_passages => {
            let scope = repo_reaper_rg_input::Scope::new(&index_root)?;
            let passages = evaluation_data
                .examples
                .par_iter()
                .zip(&evaluation_report.file_retrieval.queries)
                .map(|(example, result)| {
                    let query =
                        crate::ranked::effective_query(args, &inverted_index, &example.query);
                    let plan = crate::ranked::passage_plan(args, &inverted_index, &query, config);
                    let mut budget = args.line_budget(result.retrieved_docs.len());
                    result
                        .retrieved_docs
                        .iter()
                        .map(|path| {
                            let lines = budget.limit();
                            if lines == 0 {
                                return Ok(None);
                            }
                            let source = scope.read(path)?;
                            let analyzer = crate::ranked::analyzer(&args.ranking_algorithm);
                            let excerpt =
                                plan.select_in(path, OneIndexed::MIN, &source, analyzer, lines);
                            budget.consume(excerpt.as_ref().map_or(0, |p| p.lines()));
                            Ok(excerpt.map(|p| PredictedRange {
                                start: p.start,
                                end: p.end,
                                start_byte: p.start_byte,
                                end_byte: p.end_byte,
                            }))
                        })
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()?;
            json_report.passages = Some(passages);
            serde_json::to_writer(out, &json_report)?;
        }
        EvalOutputFormat::Json => {
            let json = serde_json::to_string_pretty(&json_report)
                .context("failed to serialize evaluation report")?;
            writeln!(out, "{json}")?;
        }
    }

    Ok(())
}

#[derive(serde::Serialize)]
struct PredictedRange {
    start: OneIndexed,
    end: OneIndexed,
    start_byte: usize,
    end_byte: usize,
}

#[derive(serde::Serialize)]
struct CorpusCoverage {
    indexed_documents: usize,
    skipped_documents: usize,
    respect_gitignore: bool,
}

#[derive(serde::Serialize)]
struct JsonReport<'a> {
    #[serde(flatten)]
    report: &'a EvaluationReport,
    corpus: CorpusCoverage,
    #[serde(skip_serializing_if = "Option::is_none")]
    passages: Option<Vec<Vec<Option<PredictedRange>>>>,
}

fn print_pretty_evaluation(out: &mut impl Write, evaluation: &EvaluationReport) -> io::Result<()> {
    writeln!(out, "{}", evaluation.file_retrieval.aggregate)?;
    writeln!(out, "\ngroundedness:")?;
    writeln!(out, "{}", evaluation.evidence.groundedness)?;
    writeln!(out, "\ntoken efficiency:")?;
    writeln!(out, "{}", evaluation.evidence.token_efficiency)?;

    if evaluation.file_retrieval.slices.is_empty() {
        return Ok(());
    }

    writeln!(out, "\nquery-shape slices:")?;
    for slice in &evaluation.file_retrieval.slices {
        writeln!(
            out,
            "  {shape} ({family}, n={count}): MAP@{k}: {map:.4}, MRR@{k}: {mrr:.4}, NDCG@{k}: {ndcg:.4}",
            shape = slice.query_shape,
            family = slice.metric_family,
            count = slice.query_count,
            k = slice.metrics.k,
            map = slice.metrics.mean_average_precision,
            mrr = slice.metrics.mean_reciprocal_rank,
            ndcg = slice.metrics.normalized_discounted_cumulative_gain,
        )?;
    }
    Ok(())
}

fn read_evaluation_baseline(path: &Path) -> Result<EvaluationReport> {
    let content = fs::read_to_string(path)
        .with_context(|| format!("failed to read eval baseline from {}", path.display()))?;

    if let Ok(report) = serde_json::from_str::<EvaluationReport>(&content) {
        return Ok(report);
    }

    let aggregate: Evaluation = serde_json::from_str(&content)
        .context("failed to parse eval baseline as an evaluation report or legacy aggregate")?;

    Ok(EvaluationReport {
        file_retrieval: repo_reaper_evaluation::metrics::FileRetrievalReport {
            aggregate,
            slices: Vec::new(),
            queries: Vec::new(),
        },
        evidence: repo_reaper_evaluation::metrics::EvidenceReport {
            status: repo_reaper_evaluation::metrics::EvidenceReportStatus::NotScored,
            queries_with_evidence: 0,
            total_evidence_spans: 0,
            groundedness: repo_reaper_evaluation::metrics::GroundednessEvaluation::default(),
            token_efficiency: TokenEfficiencyEvaluation::default(),
        },
    })
}

fn write_feature_export(
    writer: impl Write,
    inverted_index: &InvertedIndex,
    ranking_algorithm: &RankingAlgo,
    evaluation_data: &EvaluationData,
    top_n: usize,
) -> Result<()> {
    let mut output = BufWriter::new(writer);
    let mut sink = JsonlFeatureSink::new(&mut output);
    export_evaluation_features_to_sink(
        &mut sink,
        inverted_index,
        ranking_algorithm,
        evaluation_data,
        top_n,
    )?;
    output.flush().context("failed to flush feature export")
}

fn compare_evaluation_reports(
    baseline: &EvaluationReport,
    current: &EvaluationReport,
) -> EvaluationComparison {
    let aggregate = compare_evaluations(
        &baseline.file_retrieval.aggregate,
        &current.file_retrieval.aggregate,
    );
    let queries = current
        .file_retrieval
        .queries
        .iter()
        .filter_map(|current_query| {
            let baseline_query = baseline
                .file_retrieval
                .queries
                .iter()
                .find(|baseline_query| baseline_query.query == current_query.query)?;

            Some(QueryEvaluationDelta {
                query: current_query.query.clone(),
                metrics: compare_evaluations(&baseline_query.metrics, &current_query.metrics),
            })
        })
        .collect::<Vec<_>>();

    EvaluationComparison {
        file_retrieval: FileRetrievalComparison {
            aggregate,
            queries,
            regressions: Vec::new(),
        },
        evidence: EvidenceComparison {
            status: current.evidence.status.to_string(),
            baseline_queries_with_evidence: baseline.evidence.queries_with_evidence,
            current_queries_with_evidence: current.evidence.queries_with_evidence,
            baseline_total_evidence_spans: baseline.evidence.total_evidence_spans,
            current_total_evidence_spans: current.evidence.total_evidence_spans,
            token_efficiency: compare_token_efficiency(
                &baseline.evidence.token_efficiency,
                &current.evidence.token_efficiency,
            ),
        },
    }
}

fn compare_token_efficiency(
    baseline: &TokenEfficiencyEvaluation,
    current: &TokenEfficiencyEvaluation,
) -> TokenEfficiencyComparison {
    TokenEfficiencyComparison {
        baseline_returned_bytes: baseline.returned_bytes,
        current_returned_bytes: current.returned_bytes,
        baseline_estimated_returned_tokens: baseline.estimated_returned_tokens,
        current_estimated_returned_tokens: current.estimated_returned_tokens,
        baseline_relevant_evidence_bytes: baseline.relevant_evidence_bytes,
        current_relevant_evidence_bytes: current.relevant_evidence_bytes,
        baseline_evidence_density: baseline.evidence_density,
        current_evidence_density: current.evidence_density,
    }
}

fn compare_evaluations(baseline: &Evaluation, current: &Evaluation) -> EvaluationDelta {
    EvaluationDelta {
        precision_at_k: metric_delta(baseline.precision_at_k, current.precision_at_k),
        recall_at_k: metric_delta(baseline.recall_at_k, current.recall_at_k),
        // Legacy reports can have positive precision but no recorded macro F1.
        f1_at_k: (baseline.f1_at_k > 0.0 || baseline.precision_at_k == 0.0)
            .then(|| metric_delta(baseline.f1_at_k, current.f1_at_k)),
        mean_average_precision: metric_delta(
            baseline.mean_average_precision,
            current.mean_average_precision,
        ),
        mean_reciprocal_rank: metric_delta(
            baseline.mean_reciprocal_rank,
            current.mean_reciprocal_rank,
        ),
        normalized_discounted_cumulative_gain: metric_delta(
            baseline.normalized_discounted_cumulative_gain,
            current.normalized_discounted_cumulative_gain,
        ),
    }
}

fn metric_delta(baseline: f64, current: f64) -> MetricDelta {
    let raw_delta = current - baseline;
    let delta = if raw_delta.abs() < 1e-12 {
        0.0
    } else {
        raw_delta
    };

    MetricDelta {
        baseline,
        current,
        delta,
    }
}

fn collect_regressions(comparison: &EvaluationComparison, threshold: f64) -> Vec<MetricRegression> {
    let mut regressions = Vec::new();
    push_key_metric_regressions(
        &mut regressions,
        "aggregate",
        &comparison.file_retrieval.aggregate,
        threshold,
    );

    for query in &comparison.file_retrieval.queries {
        push_key_metric_regressions(&mut regressions, &query.query, &query.metrics, threshold);
    }

    regressions
}

fn push_key_metric_regressions(
    regressions: &mut Vec<MetricRegression>,
    scope: &str,
    delta: &EvaluationDelta,
    threshold: f64,
) {
    for (metric, value) in [
        ("recall_at_k", delta.recall_at_k.delta),
        (
            "f1_at_k",
            delta.f1_at_k.as_ref().map_or(0.0, |metric| metric.delta),
        ),
        ("mean_average_precision", delta.mean_average_precision.delta),
        ("mean_reciprocal_rank", delta.mean_reciprocal_rank.delta),
        (
            "normalized_discounted_cumulative_gain",
            delta.normalized_discounted_cumulative_gain.delta,
        ),
    ] {
        if value < -threshold {
            regressions.push(MetricRegression {
                scope: scope.to_string(),
                metric: metric.to_string(),
                delta: value,
            });
        }
    }
}

fn print_evaluation_comparison(
    out: &mut impl Write,
    comparison: &EvaluationComparison,
) -> io::Result<()> {
    writeln!(out, "file retrieval aggregate deltas:")?;
    print_metric_delta(
        out,
        "P",
        &comparison.file_retrieval.aggregate.precision_at_k,
    )?;
    print_metric_delta(out, "R", &comparison.file_retrieval.aggregate.recall_at_k)?;
    if let Some(f1) = &comparison.file_retrieval.aggregate.f1_at_k {
        print_metric_delta(out, "F1", f1)?;
    }
    print_metric_delta(
        out,
        "MAP",
        &comparison.file_retrieval.aggregate.mean_average_precision,
    )?;
    print_metric_delta(
        out,
        "MRR",
        &comparison.file_retrieval.aggregate.mean_reciprocal_rank,
    )?;
    print_metric_delta(
        out,
        "NDCG",
        &comparison
            .file_retrieval
            .aggregate
            .normalized_discounted_cumulative_gain,
    )?;

    if comparison.file_retrieval.queries.is_empty() {
        writeln!(out, "per-query deltas: no comparable query baselines")?;
    } else {
        writeln!(out, "per-query deltas:")?;
        for query in &comparison.file_retrieval.queries {
            writeln!(out, "  {}", query.query)?;
            print_metric_delta(out, "  MAP", &query.metrics.mean_average_precision)?;
            print_metric_delta(out, "  MRR", &query.metrics.mean_reciprocal_rank)?;
            print_metric_delta(
                out,
                "  NDCG",
                &query.metrics.normalized_discounted_cumulative_gain,
            )?;
        }
    }

    writeln!(
        out,
        "evidence metrics: {} (queries with evidence: {} -> {}, spans: {} -> {})",
        comparison.evidence.status,
        comparison.evidence.baseline_queries_with_evidence,
        comparison.evidence.current_queries_with_evidence,
        comparison.evidence.baseline_total_evidence_spans,
        comparison.evidence.current_total_evidence_spans
    )?;
    writeln!(
        out,
        "token efficiency: returned bytes {} -> {}, estimated tokens {} -> {}, evidence density {:.4} -> {:.4}",
        comparison.evidence.token_efficiency.baseline_returned_bytes,
        comparison.evidence.token_efficiency.current_returned_bytes,
        comparison
            .evidence
            .token_efficiency
            .baseline_estimated_returned_tokens,
        comparison
            .evidence
            .token_efficiency
            .current_estimated_returned_tokens,
        comparison
            .evidence
            .token_efficiency
            .baseline_evidence_density,
        comparison
            .evidence
            .token_efficiency
            .current_evidence_density
    )
}

fn print_metric_delta(out: &mut impl Write, name: &str, delta: &MetricDelta) -> io::Result<()> {
    writeln!(
        out,
        "  {name}: {baseline:.4} -> {current:.4} ({delta:+.4})",
        baseline = delta.baseline,
        current = delta.current,
        delta = delta.delta
    )
}

fn prepare_git_eval_workdir(path: &Path, fresh: bool) -> Result<()> {
    if !path.exists() {
        return Ok(());
    }

    if !fresh {
        bail!(
            "evaluation workdir {} already exists; pass --fresh to remove and reclone it, or choose a different --eval-workdir",
            path.display()
        );
    }

    if !path.is_dir() {
        bail!(
            "refusing to remove non-directory evaluation workdir {}",
            path.display()
        );
    }

    fs::remove_dir_all(path).with_context(|| {
        format!(
            "failed to clean previous evaluation workdir {}",
            path.display()
        )
    })?;

    Ok(())
}

fn ensure_command_succeeded(command: &str, output: std::process::Output) -> Result<()> {
    if output.status.success() {
        return Ok(());
    }

    bail!(
        "{command} failed with status {status}: {stderr}",
        status = output.status,
        stderr = String::from_utf8_lossy(&output.stderr).trim()
    );
}

#[cfg(test)]
mod tests {
    use super::prepare_git_eval_workdir;

    #[test]
    fn feature_export_reports_delayed_write_errors() {
        use std::io::{self, Write};

        use super::{EvaluationCorpus, EvaluationData, InvertedIndex, RankingAlgo};

        struct FlushFails;

        impl Write for FlushFails {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                Ok(bytes.len())
            }

            fn flush(&mut self) -> io::Result<()> {
                Err(io::Error::other("delayed failure"))
            }
        }

        let data = EvaluationData {
            corpus: EvaluationCorpus::Tree {
                root: Default::default(),
            },
            examples: Vec::new(),
        };
        let index = InvertedIndex::from_parts(Default::default(), Default::default());
        let error = super::write_feature_export(FlushFails, &index, &RankingAlgo::Code, &data, 10)
            .unwrap_err();
        assert_eq!(error.root_cause().to_string(), "delayed failure");
    }

    #[test]
    fn prepare_git_eval_workdir_allows_missing_directory() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("repo");

        prepare_git_eval_workdir(&path, false).unwrap();

        assert!(!path.exists());
    }

    #[test]
    fn prepare_git_eval_workdir_refuses_existing_directory_without_fresh() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("repo");
        std::fs::create_dir(&path).unwrap();

        let error = prepare_git_eval_workdir(&path, false).unwrap_err();

        assert!(error.to_string().contains("already exists; pass --fresh"));
        assert!(path.exists());
    }

    #[test]
    fn prepare_git_eval_workdir_removes_existing_directory_with_fresh() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("repo");
        std::fs::create_dir(&path).unwrap();
        std::fs::write(path.join("README.md"), "old clone").unwrap();

        prepare_git_eval_workdir(&path, true).unwrap();

        assert!(!path.exists());
    }

    #[test]
    fn prepare_git_eval_workdir_refuses_non_directory_with_fresh() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("repo");
        std::fs::write(&path, "not a directory").unwrap();

        let error = prepare_git_eval_workdir(&path, true).unwrap_err();

        assert!(
            error
                .to_string()
                .contains("refusing to remove non-directory")
        );
        assert!(path.exists());
    }
}
