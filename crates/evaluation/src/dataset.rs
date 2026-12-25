use std::path::PathBuf;

use rayon::iter::{IntoParallelIterator, ParallelIterator};
use repo_reaper_one_indexed::OneIndexed;
use repo_reaper_query::{AnalyzedQuery, QueryExpansionConfig};
use repo_reaper_tokenizer::Config;

use crate::error::EvalError;

/// An evaluation file as written in JSON, before validation.
///
/// Pass it to [`EvaluationData::parse`]. See [`EvaluationCorpus`] for how the
/// four location fields combine.
///
/// ```
/// use repo_reaper_evaluation::RawEvaluationData;
///
/// let raw: RawEvaluationData = serde_json::from_str(
///     r#"{
///         "local_root": "crates",
///         "examples": [{
///             "query": "parse config",
///             "narrative": "find where configuration is parsed",
///             "query_shape": "conceptual",
///             "results": []
///         }]
///     }"#,
/// )?;
/// assert_eq!(raw.local_root, Some("crates".into()));
/// assert_eq!(raw.examples[0].query, "parse config");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(serde::Deserialize, Debug)]
pub struct RawEvaluationData {
    /// Repository URL or path to clone. Takes precedence over `repo_path`.
    pub repo: Option<String>,
    /// Local repository path, used only when `repo` is absent.
    pub repo_path: Option<PathBuf>,
    /// Commit to check out. Required with `repo` or `repo_path`, and invalid
    /// without one.
    pub commit: Option<String>,
    /// Directory to index. With a repository it is the directory inside the
    /// checkout, defaulting to `.`; without one it is required.
    pub local_root: Option<PathBuf>,
    /// Judged queries, in file order.
    pub examples: Vec<RawExample>,
}

/// Validated evaluation data with every query analyzed.
///
/// ```
/// use repo_reaper_evaluation::{EvaluationCorpus, EvaluationData, RawEvaluationData};
/// # use repo_reaper_tokenizer::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
///
/// let raw: RawEvaluationData = serde_json::from_str(r#"{"local_root": "src", "examples": []}"#)?;
/// let data = EvaluationData::parse(raw, &config)?;
/// assert!(matches!(data.corpus, EvaluationCorpus::Tree { root } if root.ends_with("src")));
/// assert!(data.examples.is_empty());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct EvaluationData {
    /// Files the judgments refer to.
    pub corpus: EvaluationCorpus,
    /// Judged queries, in the same order as the raw data.
    pub examples: Vec<Example>,
}

impl EvaluationData {
    /// Validates `raw`, analyzing queries as plain text.
    ///
    /// Same as [`parse_with_code_search`](Self::parse_with_code_search) with
    /// `code_search_queries` false. Fails with [`EvalError::MissingCorpus`] or
    /// [`EvalError::MissingRank`]. No file is read and no path is checked.
    ///
    /// ```
    /// use repo_reaper_evaluation::{EvaluationData, RawEvaluationData};
    /// # use repo_reaper_tokenizer::Config;
    /// # use rust_stemmers::{Algorithm, Stemmer};
    /// # let config = Config {
    /// #     n_grams: 1,
    /// #     stemmer: Stemmer::create(Algorithm::English),
    /// #     stop_words: Default::default(),
    /// # };
    ///
    /// let raw: RawEvaluationData = serde_json::from_str(
    ///     r#"{"local_root": ".", "examples": [{
    ///         "query": "parser", "narrative": "", "query_shape": "identifier", "results": []
    ///     }]}"#,
    /// )?;
    /// let data = EvaluationData::parse(raw, &config)?;
    /// assert_eq!(data.examples[0].query.original_text(), "parser");
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn parse(raw: RawEvaluationData, config: &Config) -> Result<Self, EvalError> {
        Self::parse_with_code_search(raw, config, false)
    }

    /// Validates `raw`, choosing how queries are analyzed.
    ///
    /// Set `code_search_queries` when the ranking algorithm needs a fielded
    /// index, so that query terms match the code tokens stored there. Query
    /// expansion is off. Errors are those of [`parse`](Self::parse).
    ///
    /// ```
    /// use repo_reaper_evaluation::{EvaluationData, RawEvaluationData};
    /// use repo_reaper_types::Term;
    /// # use repo_reaper_tokenizer::Config;
    /// # use rust_stemmers::{Algorithm, Stemmer};
    /// # let config = Config {
    /// #     n_grams: 1,
    /// #     stemmer: Stemmer::create(Algorithm::English),
    /// #     stop_words: Default::default(),
    /// # };
    ///
    /// let raw: RawEvaluationData = serde_json::from_str(
    ///     r#"{"local_root": ".", "examples": [{
    ///         "query": "parseConfig", "narrative": "", "query_shape": "identifier", "results": []
    ///     }]}"#,
    /// )?;
    /// let data = EvaluationData::parse_with_code_search(raw, &config, true)?;
    /// // Code analysis also splits identifiers into words.
    /// let terms: Vec<_> = data.examples[0].query.terms().map(|(term, _)| term.clone()).collect();
    /// assert!(terms.contains(&Term("config".into())));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn parse_with_code_search(
        raw: RawEvaluationData,
        config: &Config,
        code_search_queries: bool,
    ) -> Result<Self, EvalError> {
        Self::parse_with_options(
            raw,
            config,
            code_search_queries,
            QueryExpansionConfig::default(),
        )
    }

    /// Validates `raw`, choosing query analysis and expansion.
    ///
    /// `expansion` is ignored unless `code_search_queries` is true. Even then only
    /// its `controlled` flag acts here; feedback terms need an index and are added
    /// at ranking time. Errors are those of [`parse`](Self::parse).
    ///
    /// ```
    /// use repo_reaper_evaluation::{EvaluationData, RawEvaluationData};
    /// use repo_reaper_query::QueryExpansionConfig;
    /// # use repo_reaper_tokenizer::Config;
    /// # use rust_stemmers::{Algorithm, Stemmer};
    /// # let config = Config {
    /// #     n_grams: 1,
    /// #     stemmer: Stemmer::create(Algorithm::English),
    /// #     stop_words: Default::default(),
    /// # };
    ///
    /// let json = r#"{"local_root": ".", "examples": [{
    ///     "query": "auth middleware", "narrative": "", "query_shape": "conceptual", "results": []
    /// }]}"#;
    /// let term_count = |controlled| {
    ///     let raw: RawEvaluationData = serde_json::from_str(json).unwrap();
    ///     let expansion = QueryExpansionConfig { controlled, feedback: false };
    ///     let data = EvaluationData::parse_with_options(raw, &config, true, expansion).unwrap();
    ///     data.examples[0].query.len()
    /// };
    /// assert_eq!(term_count(false), 2);
    /// assert!(term_count(true) > 2);
    /// ```
    pub fn parse_with_options(
        raw: RawEvaluationData,
        config: &Config,
        code_search_queries: bool,
        expansion: QueryExpansionConfig,
    ) -> Result<Self, EvalError> {
        let corpus = EvaluationCorpus::parse(raw.local_root, raw.repo, raw.repo_path, raw.commit)?;

        let examples: Result<Vec<_>, _> = raw
            .examples
            .into_par_iter()
            .map(|example| Example::parse(example, config, code_search_queries, expansion))
            .collect();

        Ok(EvaluationData {
            corpus,
            examples: examples?,
        })
    }
}

/// Where the judged files live.
///
/// | `repo` or `repo_path` | `commit` | `local_root` | Result |
/// | --- | --- | --- | --- |
/// | present | present | optional | `Git` |
/// | absent | absent | present | `Tree` |
///
/// Anything else is [`EvalError::MissingCorpus`]. In particular, a repository
/// without a commit is rejected even when `local_root` is given.
///
/// ```
/// use repo_reaper_evaluation::{EvaluationCorpus, EvaluationData, RawEvaluationData};
/// # use repo_reaper_tokenizer::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
///
/// let raw: RawEvaluationData = serde_json::from_str(
///     r#"{"repo": "https://example.com/app.git", "commit": "abc123", "examples": []}"#,
/// )?;
/// let EvaluationCorpus::Git { commit, root, .. } = EvaluationData::parse(raw, &config)?.corpus
/// else {
///     panic!("expected a pinned repository");
/// };
/// assert_eq!(commit, "abc123");
/// assert_eq!(root.to_str(), Some("."));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub enum EvaluationCorpus {
    /// A repository pinned to one commit, so that results are reproducible.
    Git {
        /// Clone source: the raw `repo`, or `repo_path` as text.
        repo: String,
        /// Revision to check out, not verified here.
        commit: String,
        /// Directory to index, relative to the checkout.
        root: PathBuf,
    },
    /// A directory on disk, used as it is.
    Tree {
        /// Directory to index.
        root: PathBuf,
    },
}

impl EvaluationCorpus {
    fn parse(
        local_root: Option<PathBuf>,
        repo: Option<String>,
        repo_path: Option<PathBuf>,
        commit: Option<String>,
    ) -> Result<Self, EvalError> {
        let repo = repo.or_else(|| repo_path.map(|path| path.display().to_string()));

        match (repo, commit) {
            (Some(repo), Some(commit)) => {
                let root = local_root.unwrap_or_else(|| PathBuf::from("."));
                Ok(EvaluationCorpus::Git { repo, commit, root })
            }
            (None, Some(_)) => Err(EvalError::MissingCorpus),
            (None, None) => local_root
                .map(|root| EvaluationCorpus::Tree { root })
                .ok_or(EvalError::MissingCorpus),
            (Some(_), None) => Err(EvalError::MissingCorpus),
        }
    }
}

/// One judged query as written in JSON.
///
/// ```
/// use repo_reaper_evaluation::dataset::{QueryShape, RawExample};
/// use repo_reaper_one_indexed::OneIndexed;
///
/// let raw: RawExample = serde_json::from_str(
///     r#"{
///         "query": "src/main.rs",
///         "narrative": "open the entry point",
///         "query_shape": "path",
///         "results": [{"path": "src/main.rs", "content": "", "relevant": true, "rank": 1}]
///     }"#,
/// )?;
/// assert_eq!(raw.query_shape, QueryShape::Path);
/// assert_eq!(raw.results[0].rank, Some(OneIndexed::MIN));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(serde::Deserialize, Debug)]
pub struct RawExample {
    /// Search text, exactly as a user would type it.
    pub query: String,
    /// What the user is trying to find, for people reading the dataset.
    pub narrative: String,
    /// Kind of query, used to group scores.
    pub query_shape: QueryShape,
    /// Judged files. Files not listed count as non-relevant.
    pub results: Vec<RawResultData>,
}

/// One judged query, analyzed and ready to run.
///
/// ```
/// use repo_reaper_evaluation::dataset::{Example, QueryShape, RawExample};
/// # use repo_reaper_tokenizer::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
///
/// let raw = RawExample {
///     query: "parser".into(),
///     narrative: "find the parser".into(),
///     query_shape: QueryShape::Identifier,
///     results: vec![],
/// };
/// let example = Example::parse(raw, &config, false, Default::default())?;
/// assert_eq!(example.query.original_text(), "parser");
/// assert_eq!(example.narrative, "find the parser");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct Example {
    /// Analyzed search text.
    pub query: AnalyzedQuery,
    /// What the user is trying to find. Never scored.
    pub narrative: String,
    /// Kind of query, used to group scores. It does not change query analysis.
    pub query_shape: QueryShape,
    /// Judged files, in the same order as the raw data.
    pub results: Vec<ResultData>,
}

impl Example {
    /// Analyzes the query and validates its judgments.
    ///
    /// `expansion` is ignored when `code_search_query` is false. Returns
    /// [`EvalError::MissingRank`] if any relevant result has no rank.
    ///
    /// ```
    /// use repo_reaper_evaluation::{EvalError, dataset::{Example, RawExample}};
    /// # use repo_reaper_tokenizer::Config;
    /// # use rust_stemmers::{Algorithm, Stemmer};
    /// # let config = Config {
    /// #     n_grams: 1,
    /// #     stemmer: Stemmer::create(Algorithm::English),
    /// #     stop_words: Default::default(),
    /// # };
    ///
    /// let raw: RawExample = serde_json::from_str(
    ///     r#"{
    ///         "query": "parser", "narrative": "", "query_shape": "identifier",
    ///         "results": [{"path": "parser.rs", "content": "", "relevant": true}]
    ///     }"#,
    /// )?;
    /// let result = Example::parse(raw, &config, true, Default::default());
    /// assert!(matches!(result, Err(EvalError::MissingRank)));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn parse(
        raw: RawExample,
        config: &Config,
        code_search_query: bool,
        expansion: QueryExpansionConfig,
    ) -> Result<Self, EvalError> {
        let results: Result<Vec<_>, _> = raw
            .results
            .into_par_iter()
            .map(ResultData::try_from)
            .collect();
        let query = if code_search_query {
            AnalyzedQuery::new_code_search_with_expansion(&raw.query, config, expansion)
        } else {
            AnalyzedQuery::new(&raw.query, config)
        };

        Ok(Example {
            query,
            narrative: raw.narrative,
            query_shape: raw.query_shape,
            results: results?,
        })
    }
}

/// Kind of search a query represents, written in snake case in JSON.
///
/// It is a label chosen by the dataset author. Scores are averaged per shape, in
/// declaration order, and [`metric_family`](Self::metric_family) says which
/// metrics matter most for it.
///
/// ```
/// use repo_reaper_evaluation::dataset::QueryShape;
///
/// let shape: QueryShape = serde_json::from_str(r#""error_message""#)?;
/// assert_eq!(shape, QueryShape::ErrorMessage);
/// assert_eq!(shape.to_string(), "error_message");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(
    serde::Deserialize, serde::Serialize, Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd,
)]
#[serde(rename_all = "snake_case")]
pub enum QueryShape {
    /// Asks about a behaviour or idea. The only shape judged on finding many
    /// relevant files.
    Conceptual,
    /// Looks for a setting or a configuration file.
    Configuration,
    /// Looks for the source of an error message.
    ErrorMessage,
    /// Names a symbol such as a function or type.
    Identifier,
    /// Looks for one known place in the code.
    Navigational,
    /// Gives all or part of a file path.
    Path,
    /// Holds a regular expression. It is still analyzed and ranked as text.
    Regex,
    /// Looks for the tests of some behaviour.
    TestFinding,
}

/// One judged file as written in JSON.
///
/// ```
/// use repo_reaper_evaluation::dataset::RawResultData;
///
/// let raw: RawResultData = serde_json::from_str(
///     r#"{"path": "vendor/parser.rs", "content": "", "relevant": false}"#,
/// )?;
/// assert_eq!(raw.rank, None);
/// assert!(raw.evidence.is_empty());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(serde::Deserialize, Debug)]
pub struct RawResultData {
    /// File path relative to the index root. It must equal the indexed path.
    pub path: String,
    /// Excerpt or note for people reading the dataset. Required, but never
    /// scored.
    pub content: String,
    /// Whether the file answers the query.
    pub relevant: bool,
    /// Order of preference, 1 being best. Required when `relevant` is true and
    /// dropped when it is false.
    pub rank: Option<OneIndexed>,
    /// Spans that support the judgment. Empty when absent.
    #[serde(default)]
    pub evidence: Vec<EvidenceSpan>,
}

/// A passage of a file that supports a judgment.
///
/// Spans match only when all three fields and the file path are equal. Overlap
/// gets no credit.
///
/// ```
/// use repo_reaper_evaluation::dataset::EvidenceSpan;
///
/// let span: EvidenceSpan = serde_json::from_str(
///     r#"{"start_line": 3, "end_line": 4, "snippet": "fn parse() {\n}"}"#,
/// )?;
/// assert_eq!(span.start_line.get(), 3);
/// assert_eq!(span.end_line.get(), 4);
/// assert_eq!(span.snippet.lines().count(), 2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(serde::Deserialize, Debug, Clone, PartialEq, Eq, Hash)]
pub struct EvidenceSpan {
    /// First line. Not checked against the file.
    pub start_line: OneIndexed,
    /// Last line, inclusive. Not checked against `start_line`.
    pub end_line: OneIndexed,
    /// Text of the span. Its byte length is what token efficiency counts.
    pub snippet: String,
}

/// One judged file with its relevance resolved.
///
/// ```
/// use repo_reaper_evaluation::dataset::{RawResultData, Relevance, ResultData};
/// use repo_reaper_one_indexed::OneIndexed;
///
/// let judged = ResultData::try_from(RawResultData {
///     path: "vendor/parser.rs".into(),
///     content: String::new(),
///     relevant: false,
///     rank: OneIndexed::new(2),
///     evidence: vec![],
/// })?;
/// // The rank of a non-relevant file is dropped.
/// assert!(matches!(judged.relevance, Relevance::NonRelevant));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct ResultData {
    /// File path relative to the index root.
    pub path: PathBuf,
    /// Excerpt or note from the dataset. Never scored.
    pub content: String,
    /// Whether the file answers the query, and how well.
    pub relevance: Relevance,
    /// Spans that support the judgment. A non-relevant file may have some too;
    /// they count as noise when the file is retrieved.
    pub evidence: Vec<EvidenceSpan>,
}

impl TryFrom<RawResultData> for ResultData {
    type Error = EvalError;

    fn try_from(raw: RawResultData) -> Result<Self, Self::Error> {
        let relevance = if raw.relevant {
            Relevance::Relevant(raw.rank.ok_or(EvalError::MissingRank)?)
        } else {
            Relevance::NonRelevant
        };

        Ok(ResultData {
            path: PathBuf::from(raw.path),
            content: raw.content,
            relevance,
            evidence: raw.evidence,
        })
    }
}

/// Judgment of one file for one query.
///
/// ```
/// use repo_reaper_evaluation::dataset::Relevance;
/// use repo_reaper_one_indexed::OneIndexed;
///
/// let judgments = [
///     Relevance::Relevant(OneIndexed::new(2).unwrap()),
///     Relevance::NonRelevant,
///     Relevance::Relevant(OneIndexed::MIN),
/// ];
/// let best = judgments
///     .iter()
///     .filter_map(|judgment| match judgment {
///         Relevance::Relevant(rank) => Some(*rank),
///         Relevance::NonRelevant => None,
///     })
///     .min();
/// assert_eq!(best, Some(OneIndexed::MIN));
/// ```
pub enum Relevance {
    /// Answers the query. Holds the order of preference, where 1 is best and
    /// equal numbers are ties. Feature export uses it; metrics do not.
    Relevant(OneIndexed),
    /// Judged and found not to answer the query.
    NonRelevant,
}

#[cfg(test)]
mod tests {
    use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
    use repo_reaper_tokenizer::Config;
    use rust_stemmers::{Algorithm, Stemmer};

    use super::{EvaluationCorpus, EvaluationData, QueryShape, RawEvaluationData};

    fn test_config() -> Config {
        Config {
            n_grams: 1,
            stemmer: Stemmer::create(Algorithm::English),
            stop_words: stop_words::get(stop_words::LANGUAGE::English)
                .par_iter()
                .map(|word| word.to_string())
                .collect(),
        }
    }

    #[test]
    fn parse_accepts_local_root_with_query_shape_and_evidence() {
        let raw: RawEvaluationData = serde_json::from_str(
            r#"{
                "local_root": "crates",
                "examples": [{
                    "query": "bm25 score",
                    "narrative": "find bm25 scoring implementation",
                    "query_shape": "conceptual",
                    "results": [{
                        "path": "core/src/ranking/bm25.rs",
                        "content": "bm25 score implementation",
                        "relevant": true,
                        "rank": 1,
                        "evidence": [{
                            "start_line": 35,
                            "end_line": 50,
                            "snippet": "impl Scorer for BM25"
                        }]
                    }]
                }]
            }"#,
        )
        .unwrap();

        let parsed = EvaluationData::parse(raw, &test_config()).unwrap();

        assert!(matches!(parsed.corpus, EvaluationCorpus::Tree { .. }));
        assert_eq!(parsed.examples[0].query_shape, QueryShape::Conceptual);
        assert_eq!(
            parsed.examples[0].results[0].evidence[0].start_line.get(),
            35
        );
    }

    #[test]
    fn rejects_zero_ranks_and_line_numbers() {
        let result = r#"{"path":"main.rs","content":"","relevant":true,"rank":0}"#;
        assert!(serde_json::from_str::<super::RawResultData>(result).is_err());
        for span in [
            r#"{"start_line":0,"end_line":1,"snippet":"x"}"#,
            r#"{"start_line":1,"end_line":0,"snippet":"x"}"#,
        ] {
            assert!(serde_json::from_str::<super::EvidenceSpan>(span).is_err());
        }
    }

    #[test]
    fn parse_accepts_all_query_shapes() {
        for (raw_shape, expected_shape) in [
            ("navigational", QueryShape::Navigational),
            ("conceptual", QueryShape::Conceptual),
            ("identifier", QueryShape::Identifier),
            ("path", QueryShape::Path),
            ("regex", QueryShape::Regex),
            ("error_message", QueryShape::ErrorMessage),
            ("configuration", QueryShape::Configuration),
            ("test_finding", QueryShape::TestFinding),
        ] {
            let raw = format!(
                r#"{{
                    "local_root": "crates",
                    "examples": [{{
                        "query": "{raw_shape}",
                        "narrative": "shape parse",
                        "query_shape": "{raw_shape}",
                        "results": []
                    }}]
                }}"#
            );
            let raw: RawEvaluationData = serde_json::from_str(&raw).unwrap();
            let parsed = EvaluationData::parse(raw, &test_config()).unwrap();

            assert_eq!(parsed.examples[0].query_shape, expected_shape);
        }
    }

    #[test]
    fn parse_pins_git_corpus_to_commit_and_subdirectory() {
        let raw: RawEvaluationData = serde_json::from_str(
            r#"{
                "repo": ".",
                "commit": "abc123",
                "local_root": "crates",
                "examples": []
            }"#,
        )
        .unwrap();

        let parsed = EvaluationData::parse(raw, &test_config()).unwrap();

        assert!(matches!(
            parsed.corpus,
            EvaluationCorpus::Git {
                ref repo,
                ref commit,
                ref root,
            } if repo == "." && commit == "abc123" && root == &std::path::PathBuf::from("crates")
        ));
    }
}
