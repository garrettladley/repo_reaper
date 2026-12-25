use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
use repo_reaper_index::InvertedIndex;
use repo_reaper_ranking::RankingAlgo;

use super::{
    Evaluation, EvaluationReport, EvidenceReport, EvidenceReportStatus, FileRetrievalReport,
    GroundednessEvaluation, QueryEvaluation, TestQuery, TestSet, TokenEfficiencyEvaluation,
    aggregate_groundedness, aggregate_token_efficiency, average_evaluations,
    evaluate_groundedness_at_k, evaluate_query_at_k, evaluate_token_efficiency_at_k,
    file_retrieval::evaluation_slices,
};

impl TestSet {
    /// Runs every query and returns only the file retrieval scores, averaged.
    ///
    /// This does all the work of [`evaluate_report`](Self::evaluate_report) and
    /// drops the rest. A set with no queries scores zero, with `k` 0.
    ///
    /// ```
    /// use repo_reaper_evaluation::{TestQuery, TestSet, dataset::QueryShape};
    /// use repo_reaper_query::AnalyzedQuery;
    /// use repo_reaper_ranking::RankingAlgo;
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_tokenizer::n_gram_transform;
    /// # use repo_reaper_tokenizer::Config;
    /// # use rust_stemmers::{Algorithm, Stemmer};
    /// # let config = Config {
    /// #     n_grams: 1,
    /// #     stemmer: Stemmer::create(Algorithm::English),
    /// #     stop_words: Default::default(),
    /// # };
    /// let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("parser.rs"), "parse parse")?;
    /// std::fs::write(dir.path().join("lexer.rs"), "parse tokens")?;
    /// let index = InvertedIndex::new(
    ///     dir.path(),
    ///     |text| n_gram_transform(text, &config),
    ///     Some(dir.path()),
    /// );
    ///
    /// let tests = TestSet {
    ///     ranking_algorithm: RankingAlgo::BM25(Default::default()),
    ///     queries: vec![TestQuery {
    ///         query: AnalyzedQuery::new("parse", &config),
    ///         query_shape: QueryShape::Identifier,
    ///         relevant_docs: vec!["lexer.rs".into()],
    ///         groundedness_results: vec![],
    ///         evidence_span_count: 0,
    ///     }],
    ///     feedback_expansion: false,
    /// };
    /// // parser.rs says "parse" more often, so lexer.rs comes second.
    /// let scores = tests.evaluate(&index, 2);
    /// assert_eq!(scores.mean_reciprocal_rank, 0.5);
    /// assert_eq!(scores.recall_at_k, 1.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn evaluate(&self, inverted_index: &InvertedIndex, top_n: usize) -> Evaluation {
        self.evaluate_report(inverted_index, top_n)
            .file_retrieval
            .aggregate
    }

    /// Runs every query and returns averages, slices and per-query scores.
    ///
    /// Queries run in parallel, but are reported in input order. `top_n` is both
    /// the number of results requested and the cutoff `k` of every metric. A
    /// query that retrieves nothing scores zero and still counts in the
    /// averages. Judged paths must be equal to the paths in the index.
    ///
    /// ```
    /// use repo_reaper_evaluation::{TestQuery, TestSet, dataset::QueryShape};
    /// use repo_reaper_query::AnalyzedQuery;
    /// use repo_reaper_ranking::RankingAlgo;
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_tokenizer::n_gram_transform;
    /// # use repo_reaper_tokenizer::Config;
    /// # use rust_stemmers::{Algorithm, Stemmer};
    /// # let config = Config {
    /// #     n_grams: 1,
    /// #     stemmer: Stemmer::create(Algorithm::English),
    /// #     stop_words: Default::default(),
    /// # };
    /// let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("parser.rs"), "parse parse")?;
    /// std::fs::write(dir.path().join("lexer.rs"), "parse tokens")?;
    /// let index = InvertedIndex::new(
    ///     dir.path(),
    ///     |text| n_gram_transform(text, &config),
    ///     Some(dir.path()),
    /// );
    ///
    /// let tests = TestSet {
    ///     ranking_algorithm: RankingAlgo::BM25(Default::default()),
    ///     queries: vec![TestQuery {
    ///         query: AnalyzedQuery::new("parse", &config),
    ///         query_shape: QueryShape::Conceptual,
    ///         relevant_docs: vec!["parser.rs".into()],
    ///         groundedness_results: vec![],
    ///         evidence_span_count: 0,
    ///     }],
    ///     feedback_expansion: false,
    /// };
    /// let report = tests.evaluate_report(&index, 10);
    /// let query = &report.file_retrieval.queries[0];
    /// assert_eq!(query.retrieved_docs, ["parser.rs", "lexer.rs"].map(std::path::PathBuf::from));
    /// // The files hold 11 and 12 bytes.
    /// assert_eq!(query.token_efficiency.returned_bytes, 23);
    /// assert_eq!(report.file_retrieval.slices[0].query_count, 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.evaluate", level = "info", skip_all, fields(queries = self.queries.len(), top_n = top_n)))]
    pub fn evaluate_report(
        &self,
        inverted_index: &InvertedIndex,
        top_n: usize,
    ) -> EvaluationReport {
        let evaluated_queries: Vec<EvaluatedQuery> = self
            .queries
            .par_iter()
            .map(|query| {
                evaluate_query(
                    &self.ranking_algorithm,
                    inverted_index,
                    query,
                    top_n,
                    self.feedback_expansion,
                )
            })
            .collect();
        let queries = evaluated_queries
            .iter()
            .map(|query| query.file_retrieval.clone())
            .collect::<Vec<_>>();

        let aggregate = average_evaluations(
            &queries
                .iter()
                .map(|query| query.metrics.clone())
                .collect::<Vec<_>>(),
        );

        let queries_with_evidence = self
            .queries
            .iter()
            .filter(|query| query.evidence_span_count > 0)
            .count();
        let total_evidence_spans = self
            .queries
            .iter()
            .map(|query| query.evidence_span_count)
            .sum();
        let slice_inputs = queries
            .iter()
            .map(|query| (query.query_shape, query.metrics.clone()))
            .collect::<Vec<_>>();

        EvaluationReport {
            file_retrieval: FileRetrievalReport {
                aggregate,
                slices: evaluation_slices(&slice_inputs),
                queries,
            },
            evidence: EvidenceReport {
                status: EvidenceReportStatus::Scored,
                queries_with_evidence,
                total_evidence_spans,
                groundedness: aggregate_groundedness(
                    &evaluated_queries
                        .iter()
                        .map(|query| query.groundedness.clone())
                        .collect::<Vec<_>>(),
                ),
                token_efficiency: aggregate_token_efficiency(
                    &evaluated_queries
                        .iter()
                        .map(|query| query.token_efficiency.clone())
                        .collect::<Vec<_>>(),
                ),
            },
        }
    }
}

struct EvaluatedQuery {
    file_retrieval: QueryEvaluation,
    groundedness: GroundednessEvaluation,
    token_efficiency: TokenEfficiencyEvaluation,
}

fn evaluate_query(
    ranking_algorithm: &RankingAlgo,
    inverted_index: &InvertedIndex,
    query: &TestQuery,
    top_n: usize,
    feedback_expansion: bool,
) -> EvaluatedQuery {
    let ranked_docs = if feedback_expansion {
        ranking_algorithm.rank_with_feedback(inverted_index, &query.query, top_n, top_n.min(3), 6)
    } else {
        ranking_algorithm.rank(inverted_index, &query.query, top_n)
    }
    .map(|ranking| ranking.0)
    .unwrap_or_default();

    let metrics = evaluate_query_at_k(&ranked_docs, &query.relevant_docs, top_n);
    let groundedness = evaluate_groundedness_at_k(&ranked_docs, &query.groundedness_results, top_n);
    let token_efficiency = evaluate_token_efficiency_at_k(
        &ranked_docs,
        &query.groundedness_results,
        inverted_index,
        top_n,
    );
    let retrieved_docs = ranked_docs
        .into_iter()
        .map(|score| score.doc_path)
        .collect::<Vec<_>>();

    EvaluatedQuery {
        file_retrieval: QueryEvaluation {
            query: query.query.original_text().to_string(),
            query_shape: query.query_shape,
            metrics,
            relevant_docs: query.relevant_docs.clone(),
            retrieved_docs,
            token_efficiency: token_efficiency.clone(),
        },
        groundedness,
        token_efficiency,
    }
}
