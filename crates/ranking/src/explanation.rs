//! Breakdowns of a ranked score by term, field, position and static file quality.
//!
//! Produced by [`RankingAlgo::rank_with_explanations`]. The parts add up to the final score, apart from
//! floating-point rounding.
//!
//! ```
//! # use std::{convert::Infallible, path::Path};
//! # use repo_reaper_index::InvertedIndex;
//! # use repo_reaper_query::AnalyzedQuery;
//! # use repo_reaper_reader::IndexMode;
//! # use repo_reaper_tokenizer::Config;
//! # use rust_stemmers::{Algorithm, Stemmer};
//! # let config = Config {
//! #     n_grams: 1,
//! #     stemmer: Stemmer::create(Algorithm::English),
//! #     stop_words: Default::default(),
//! # };
//! # let build_index = |files: &[(&str, &str)], mode| {
//! #     let paths = files.iter().map(|(path, _)| path.into()).collect();
//! #     let read = |path: &Path| {
//! #         let file = files.iter().find(|(name, _)| Path::new(name) == path);
//! #         Ok::<_, Infallible>(file.unwrap().1.to_owned())
//! #     };
//! #     let Ok(index) = InvertedIndex::try_from_paths(paths, read, &config, mode, None);
//! #     index
//! # };
//! use repo_reaper_ranking::RankingAlgo;
//!
//! let index = build_index(&[("a.txt", "red blue"), ("b.txt", "red")], IndexMode::Ranked);
//! let query = AnalyzedQuery::new_code_search("red blue", &config);
//! let algo: RankingAlgo = "bm25-proximity".parse()?;
//!
//! let ranked = algo.rank_with_explanations(&index, &query, 1).unwrap();
//! let why = &ranked.results[0].explanation;
//! let terms: f64 = why.terms.iter().map(|term| term.contribution).sum();
//! let quality: f64 = why.static_quality.iter().map(|part| part.contribution).sum();
//! assert!((why.final_score - (terms + why.positional_bonus + quality)).abs() < 1e-9);
//! # Ok::<(), String>(())
//! ```

use repo_reaper_postings::{PostingList, TermDocument};
use repo_reaper_query::{AnalyzedQuery, QueryIntent};
use repo_reaper_reader::{RankedIndexReader, idf};
use repo_reaper_types::{DocId, DocumentField, Term};

use crate::{
    BM25, BM25F, BM25FHyperParams, BM25HyperParams, CosineSimilarity, QueryLikelihood, RankingAlgo,
    TFIDF,
};

/// Ranked results, each with a breakdown of its score.
///
/// ```
/// # use std::{convert::Infallible, path::Path};
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_query::AnalyzedQuery;
/// # use repo_reaper_reader::IndexMode;
/// # use repo_reaper_tokenizer::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
/// # let build_index = |files: &[(&str, &str)], mode| {
/// #     let paths = files.iter().map(|(path, _)| path.into()).collect();
/// #     let read = |path: &Path| {
/// #         let file = files.iter().find(|(name, _)| Path::new(name) == path);
/// #         Ok::<_, Infallible>(file.unwrap().1.to_owned())
/// #     };
/// #     let Ok(index) = InvertedIndex::try_from_paths(paths, read, &config, mode, None);
/// #     index
/// # };
/// use repo_reaper_ranking::RankingAlgo;
///
/// let index = build_index(&[("a.txt", "token"), ("b.txt", "token token")], IndexMode::Plain);
/// let query = AnalyzedQuery::new("token", &config);
/// let algo = RankingAlgo::BM25(Default::default());
///
/// let ranked = algo.rank_with_explanations(&index, &query, 10).unwrap();
/// let paths: Vec<_> = ranked.results.iter().map(|hit| &hit.score.doc_path).collect();
/// assert_eq!(paths, [Path::new("b.txt"), Path::new("a.txt")]);
/// ```
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ScoredWithExplanations {
    /// Best match first, in the same order as [`RankingAlgo::rank`].
    pub results: Vec<ScoreWithExplanation>,
}

/// One ranked document and the reasons for its score.
///
/// ```
/// # use std::{convert::Infallible, path::Path};
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_query::AnalyzedQuery;
/// # use repo_reaper_reader::IndexMode;
/// # use repo_reaper_tokenizer::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
/// # let build_index = |files: &[(&str, &str)], mode| {
/// #     let paths = files.iter().map(|(path, _)| path.into()).collect();
/// #     let read = |path: &Path| {
/// #         let file = files.iter().find(|(name, _)| Path::new(name) == path);
/// #         Ok::<_, Infallible>(file.unwrap().1.to_owned())
/// #     };
/// #     let Ok(index) = InvertedIndex::try_from_paths(paths, read, &config, mode, None);
/// #     index
/// # };
/// use repo_reaper_ranking::RankingAlgo;
///
/// let index = build_index(&[("a.txt", "token lock"), ("b.txt", "heap")], IndexMode::Plain);
/// let query = AnalyzedQuery::new("token", &config);
/// let ranked = RankingAlgo::TFIDF.rank_with_explanations(&index, &query, 1).unwrap();
///
/// let hit = &ranked.results[0];
/// assert_eq!(hit.score.doc_path, Path::new("a.txt"));
/// assert_eq!(hit.explanation.final_score, hit.score.score);
/// assert_eq!(hit.explanation.terms[0].term, "token");
/// ```
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ScoreWithExplanation {
    /// Path and final score.
    pub score: super::Score,
    /// Parts that add up to the score.
    pub explanation: ScoreExplanation,
}

/// The parts of one document's score.
///
/// `final_score` equals the term contributions, `positional_bonus` and the static quality contributions
/// added together, apart from rounding.
///
/// ```
/// # use std::{convert::Infallible, path::Path};
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_query::AnalyzedQuery;
/// # use repo_reaper_reader::IndexMode;
/// # use repo_reaper_tokenizer::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
/// # let build_index = |files: &[(&str, &str)], mode| {
/// #     let paths = files.iter().map(|(path, _)| path.into()).collect();
/// #     let read = |path: &Path| {
/// #         let file = files.iter().find(|(name, _)| Path::new(name) == path);
/// #         Ok::<_, Infallible>(file.unwrap().1.to_owned())
/// #     };
/// #     let Ok(index) = InvertedIndex::try_from_paths(paths, read, &config, mode, None);
/// #     index
/// # };
/// use repo_reaper_ranking::RankingAlgo;
///
/// let index = build_index(&[("a.txt", "red blue"), ("b.txt", "red")], IndexMode::Ranked);
/// let query = AnalyzedQuery::new_code_search("red blue", &config);
/// let algo = RankingAlgo::BM25Proximity(Default::default(), Default::default());
///
/// let ranked = algo.rank_with_explanations(&index, &query, 10).unwrap();
/// let [both, one] = &ranked.results[..] else { panic!("two files match") };
/// assert_eq!(both.explanation.terms.len(), 2);
/// assert_eq!(both.explanation.positional_bonus, 0.75); // the words are adjacent
/// assert_eq!(one.explanation.terms.len(), 1);
/// assert_eq!(one.explanation.positional_bonus, 0.0);
/// ```
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ScoreExplanation {
    /// Score used for ranking, including the static file prior.
    pub final_score: f64,
    /// Credit for phrases and nearby terms. Always 0.0 except for [`RankingAlgo::Code`] and
    /// [`RankingAlgo::BM25Proximity`].
    pub positional_bonus: f64,
    /// Kind of query detected. Affects field weights in BM25F and code ranking.
    pub query_intent: QueryIntent,
    /// One entry per matching query term, in ascending term order. Query likelihood also lists terms the
    /// document lacks.
    pub terms: Vec<TermExplanation>,
    /// Every file quality signal in a fixed order, including those that contribute 0.0.
    pub static_quality: Vec<StaticQualityContribution>,
}

/// One query term's share of a document's score.
///
/// ```
/// # use std::{convert::Infallible, path::Path};
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_query::AnalyzedQuery;
/// # use repo_reaper_reader::IndexMode;
/// # use repo_reaper_tokenizer::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
/// # let build_index = |files: &[(&str, &str)], mode| {
/// #     let paths = files.iter().map(|(path, _)| path.into()).collect();
/// #     let read = |path: &Path| {
/// #         let file = files.iter().find(|(name, _)| Path::new(name) == path);
/// #         Ok::<_, Infallible>(file.unwrap().1.to_owned())
/// #     };
/// #     let Ok(index) = InvertedIndex::try_from_paths(paths, read, &config, mode, None);
/// #     index
/// # };
/// use repo_reaper_ranking::RankingAlgo;
///
/// let index = build_index(
///     &[("a.txt", "token token lock"), ("b.txt", "lock"), ("c.txt", "lock")],
///     IndexMode::Plain,
/// );
/// let query = AnalyzedQuery::new("token lock", &config);
/// let algo = RankingAlgo::BM25(Default::default());
/// let ranked = algo.rank_with_explanations(&index, &query, 1).unwrap();
///
/// let [lock, token] = &ranked.results[0].explanation.terms[..] else { panic!("both terms match") };
/// assert_eq!((token.term_frequency, token.document_frequency), (2, 1));
/// assert_eq!((lock.term_frequency, lock.document_frequency), (1, 3));
/// assert!(token.contribution > lock.contribution);
/// assert_eq!(token.provenance, "original");
/// ```
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct TermExplanation {
    /// Term as indexed, which may be stemmed.
    pub term: String,
    /// Where the term came from: `original`, `controlled_expansion` or `feedback`.
    pub provenance: String,
    /// Weight of the term in the query. Code ranking reports its own importance estimate, which also depends
    /// on how the query mentions the term.
    pub query_weight: f64,
    /// Occurrences of the term in the document. Fielded indexes add up all fields.
    pub term_frequency: usize,
    /// Number of documents in the index that contain the term.
    pub document_frequency: usize,
    /// Inverse document frequency: higher for rarer terms. Code ranking clamps it to 0.10 through 7.0.
    pub idf: f64,
    /// Shares of `contribution` by field. Empty for an unfielded index or a term the document lacks.
    pub matched_fields: Vec<FieldContribution>,
    /// Amount added to the score. Negative in query likelihood, which sums log probabilities.
    pub contribution: f64,
}

/// The effect of one query-independent file property on the score.
///
/// ```
/// # use std::{convert::Infallible, path::Path};
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_query::AnalyzedQuery;
/// # use repo_reaper_reader::IndexMode;
/// # use repo_reaper_tokenizer::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
/// # let build_index = |files: &[(&str, &str)], mode| {
/// #     let paths = files.iter().map(|(path, _)| path.into()).collect();
/// #     let read = |path: &Path| {
/// #         let file = files.iter().find(|(name, _)| Path::new(name) == path);
/// #         Ok::<_, Infallible>(file.unwrap().1.to_owned())
/// #     };
/// #     let Ok(index) = InvertedIndex::try_from_paths(paths, read, &config, mode, None);
/// #     index
/// # };
/// use repo_reaper_ranking::RankingAlgo;
///
/// let index = build_index(&[("tests/lock.txt", "lock")], IndexMode::Plain);
/// let query = AnalyzedQuery::new("lock", &config);
/// let ranked = RankingAlgo::TFIDF.rank_with_explanations(&index, &query, 1).unwrap();
///
/// let signals = &ranked.results[0].explanation.static_quality;
/// let test = signals.iter().find(|part| part.signal == "test").unwrap();
/// assert_eq!(test.value, 1.0);
/// assert_eq!(test.contribution, -0.08); // tests rank slightly lower
/// ```
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct StaticQualityContribution {
    /// Name of the signal, such as `generated` or `file_depth`.
    pub signal: String,
    /// Raw measurement. Flags are 0.0 or 1.0, and other signals are counts or bytes.
    pub value: f64,
    /// Amount added to the score. Negative for a penalty.
    pub contribution: f64,
}

/// One document field's share of a term's contribution.
///
/// BM25F and code ranking split by weighted field evidence. Other algorithms split in proportion to
/// frequency.
///
/// ```
/// # use std::{convert::Infallible, path::Path};
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_query::AnalyzedQuery;
/// # use repo_reaper_reader::IndexMode;
/// # use repo_reaper_tokenizer::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
/// # let build_index = |files: &[(&str, &str)], mode| {
/// #     let paths = files.iter().map(|(path, _)| path.into()).collect();
/// #     let read = |path: &Path| {
/// #         let file = files.iter().find(|(name, _)| Path::new(name) == path);
/// #         Ok::<_, Infallible>(file.unwrap().1.to_owned())
/// #     };
/// #     let Ok(index) = InvertedIndex::try_from_paths(paths, read, &config, mode, None);
/// #     index
/// # };
/// use repo_reaper_ranking::{BM25FHyperParams, RankingAlgo};
/// use repo_reaper_types::DocumentField;
///
/// let index = build_index(&[("lock.txt", "acquire the lock")], IndexMode::Ranked);
/// let query = AnalyzedQuery::new_code_search("lock", &config);
/// let algo = RankingAlgo::BM25F(BM25FHyperParams::code_search_defaults());
/// let ranked = algo.rank_with_explanations(&index, &query, 1).unwrap();
///
/// let term = &ranked.results[0].explanation.terms[0];
/// let field = |wanted| term.matched_fields.iter().find(|part| part.field == wanted).unwrap();
/// let (name, content) = (field(DocumentField::FileName), field(DocumentField::Content));
/// assert_eq!((content.term_frequency, content.field_length), (1, 3));
/// assert!(name.contribution > content.contribution);
///
/// // JSON names the field by its label, as feature exports do.
/// assert_eq!(serde_json::to_value(name).unwrap()["field"], "filename");
/// ```
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct FieldContribution {
    /// Field in which the term matched. Serialized as its [`DocumentField::as_str`] label.
    #[serde(serialize_with = "field_label")]
    pub field: DocumentField,
    /// Occurrences of the term in this field.
    pub term_frequency: usize,
    /// Length of this field in the document, in tokens.
    pub field_length: usize,
    /// Weight applied to the field after any intent adjustment. 1.0 for algorithms without field weights.
    pub field_weight: f64,
    /// Part of the term's contribution. Shares of all matched fields add up to it, apart from rounding.
    pub contribution: f64,
}

fn field_label<S: serde::Serializer>(field: &DocumentField, out: S) -> Result<S::Ok, S::Error> {
    out.serialize_str(field.as_str())
}

impl RankingAlgo {
    /// Ranks like [`rank`](Self::rank) and explains the score of each result.
    ///
    /// Returns `None` in the same cases as `rank`. Explaining looks up every query term again for each result,
    /// so keep `top_n` small.
    ///
    /// ```
    /// # use std::{convert::Infallible, path::Path};
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_query::AnalyzedQuery;
    /// # use repo_reaper_reader::IndexMode;
    /// # use repo_reaper_tokenizer::Config;
    /// # use rust_stemmers::{Algorithm, Stemmer};
    /// # let config = Config {
    /// #     n_grams: 1,
    /// #     stemmer: Stemmer::create(Algorithm::English),
    /// #     stop_words: Default::default(),
    /// # };
    /// # let build_index = |files: &[(&str, &str)], mode| {
    /// #     let paths = files.iter().map(|(path, _)| path.into()).collect();
    /// #     let read = |path: &Path| {
    /// #         let file = files.iter().find(|(name, _)| Path::new(name) == path);
    /// #         Ok::<_, Infallible>(file.unwrap().1.to_owned())
    /// #     };
    /// #     let Ok(index) = InvertedIndex::try_from_paths(paths, read, &config, mode, None);
    /// #     index
    /// # };
    /// use repo_reaper_ranking::RankingAlgo;
    ///
    /// let index = build_index(&[("a.txt", "token"), ("b.txt", "lock")], IndexMode::Plain);
    /// let algo = RankingAlgo::BM25(Default::default());
    ///
    /// let query = AnalyzedQuery::new("token", &config);
    /// let ranked = algo.rank_with_explanations(&index, &query, 5).unwrap();
    /// assert_eq!(ranked.results[0].score, algo.rank(&index, &query, 5).unwrap().0[0]);
    /// assert_eq!(ranked.results[0].explanation.terms[0].document_frequency, 1);
    ///
    /// let absent = AnalyzedQuery::new("absent", &config);
    /// assert_eq!(algo.rank_with_explanations(&index, &absent, 5), None);
    /// ```
    pub fn rank_with_explanations<I>(
        &self,
        index: &I,
        query: &AnalyzedQuery,
        top_n: usize,
    ) -> Option<ScoredWithExplanations>
    where
        I: RankedIndexReader + Sync,
    {
        let ranked = self.rank(index, query, top_n)?;
        let code = matches!(self, Self::Code).then(|| crate::code::Plan::new(index, query));
        let results = ranked
            .0
            .into_iter()
            .filter_map(|score| {
                let doc_id = index.doc_id(&score.doc_path)?;
                Some(ScoreWithExplanation {
                    explanation: self.explain_doc(index, query, doc_id, score.score, code.as_ref()),
                    score,
                })
            })
            .collect::<Vec<_>>();

        Some(ScoredWithExplanations { results })
    }

    fn explain_doc<I>(
        &self,
        index: &I,
        query: &AnalyzedQuery,
        doc_id: DocId,
        final_score: f64,
        code: Option<&crate::code::Plan<'_>>,
    ) -> ScoreExplanation
    where
        I: RankedIndexReader + Sync,
    {
        let terms = match self {
            Self::Code => crate::code::explain(index, code.expect("code query plan"), doc_id),
            RankingAlgo::BM25(hyper_params) => explain_bm25(index, query, doc_id, hyper_params),
            RankingAlgo::BM25F(hyper_params) => explain_bm25f(index, query, doc_id, hyper_params),
            RankingAlgo::BM25Proximity(hyper_params, _) => {
                explain_bm25(index, query, doc_id, hyper_params)
            }
            Self::CosineSimilarity => {
                let scorer = CosineSimilarity::prepare(index, query);
                let norm = index.document_norm(doc_id).unwrap_or_default();
                explain_scalar(index, query, doc_id, |_, weight, hit, idf| {
                    scorer.contribution(weight, hit?.term_freq(), idf, norm)
                })
            }
            Self::TFIDF => explain_scalar(index, query, doc_id, |_, weight, hit, idf| {
                Some(TFIDF::contribution(weight, hit?, idf))
            }),
            Self::QueryLikelihood(params) => {
                let scorer = QueryLikelihood {
                    params: params.clone(),
                };
                // Smoothing assigns probability to absent terms too.
                explain_scalar(index, query, doc_id, |term, weight, _, _| {
                    Some(weight * scorer.smoothed_term_probability(index, doc_id, term).ln())
                })
            }
        };

        let positional_bonus = match self {
            Self::Code => {
                if let Some(config) = crate::code::phrase_config(query) {
                    code.expect("code query plan")
                        .phrase_bonus(crate::proximity::positional_bonus(
                            index, query, doc_id, &config,
                        ))
                } else {
                    code.expect("code query plan")
                        .local_bonus(index, doc_id)
                        .map_or(0.0, |factor| {
                            factor * terms.iter().map(|t| t.contribution).sum::<f64>()
                        })
                }
            }
            Self::BM25Proximity(_, config) => {
                crate::proximity::positional_bonus(index, query, doc_id, config)
            }
            _ => 0.0,
        };
        ScoreExplanation {
            final_score,
            positional_bonus,
            query_intent: query.intent(),
            terms,
            static_quality: static_quality_explanation(index, doc_id),
        }
    }
}

fn explain_bm25<I>(
    index: &I,
    query: &AnalyzedQuery,
    doc_id: DocId,
    hyper_params: &BM25HyperParams,
) -> Vec<TermExplanation>
where
    I: RankedIndexReader + Sync,
{
    let scorer = BM25 {
        hyper_params: hyper_params.clone(),
    };
    let avgdl = index.avg_doc_length();
    let num_docs = index.num_docs();

    query
        .terms()
        .filter_map(|(term, query_term)| {
            let documents = index.postings(term)?;
            let term_doc = documents.get(doc_id)?;
            let term_idf = idf(num_docs, documents.len());
            let contribution = scorer.score_term(
                query_term.weight,
                term_idf,
                term_doc.term_freq() as f64,
                term_doc.length() as f64,
                avgdl,
            );

            Some(TermExplanation {
                term: term.0.clone(),
                provenance: query_term.provenance.as_str().to_string(),
                query_weight: query_term.weight,
                term_frequency: term_doc.term_freq(),
                document_frequency: documents.len(),
                idf: term_idf,
                matched_fields: field_contributions(term_doc, contribution),
                contribution,
            })
        })
        .collect()
}

fn explain_scalar(
    index: &impl RankedIndexReader,
    query: &AnalyzedQuery,
    doc_id: DocId,
    score: impl Fn(&Term, f64, Option<&TermDocument>, f64) -> Option<f64>,
) -> Vec<TermExplanation> {
    query
        .terms()
        .filter_map(|(term, info)| {
            let docs = index.postings(term);
            let hit = docs.as_ref().and_then(|docs| docs.get(doc_id));
            let df = docs.as_ref().map_or(0, PostingList::len);
            let idf = idf(index.num_docs(), df);
            let contribution = score(term, info.weight, hit, idf)?;
            Some(TermExplanation {
                term: term.0.clone(),
                provenance: info.provenance.as_str().to_owned(),
                query_weight: info.weight,
                term_frequency: hit.map_or(0, |hit| hit.term_freq()),
                document_frequency: df,
                idf,
                matched_fields: hit
                    .map_or_else(Vec::new, |hit| field_contributions(hit, contribution)),
                contribution,
            })
        })
        .collect()
}

fn explain_bm25f<I>(
    index: &I,
    query: &AnalyzedQuery,
    doc_id: DocId,
    hyper_params: &BM25FHyperParams,
) -> Vec<TermExplanation>
where
    I: RankedIndexReader + Sync,
{
    let scorer = BM25F {
        hyper_params: hyper_params.clone(),
    };
    let num_docs = index.num_docs();

    query
        .terms()
        .filter_map(|(term, query_term)| {
            let documents = index.postings(term)?;
            let term_doc = documents.get(doc_id)?;
            let term_idf = idf(num_docs, documents.len());
            let weighted_tf = scorer.weighted_term_frequency(index, term_doc, query.intent());
            let contribution = scorer.score_weighted_tf(query_term.weight, term_idf, weighted_tf);

            Some(TermExplanation {
                term: term.0.clone(),
                provenance: query_term.provenance.as_str().to_string(),
                query_weight: query_term.weight,
                term_frequency: term_doc.term_freq(),
                document_frequency: documents.len(),
                idf: term_idf,
                matched_fields: term_doc
                    .matched_fields()
                    .map(|(field, tf, length)| {
                        let tf_share = if weighted_tf == 0.0 {
                            0.0
                        } else {
                            scorer.field_tf(index, field, tf, length, query.intent()) / weighted_tf
                        };
                        FieldContribution {
                            field,
                            term_frequency: tf,
                            field_length: length,
                            field_weight: hyper_params.intent_field_weight(field, query.intent()),
                            contribution: contribution * tf_share,
                        }
                    })
                    .collect(),
                contribution,
            })
        })
        .collect()
}

fn field_contributions(doc: &TermDocument, contribution: f64) -> Vec<FieldContribution> {
    doc.matched_fields()
        .map(|(field, tf, length)| FieldContribution {
            field,
            term_frequency: tf,
            field_length: length,
            field_weight: 1.0,
            contribution: if doc.term_freq() == 0 {
                0.0
            } else {
                contribution * tf as f64 / doc.term_freq() as f64
            },
        })
        .collect()
}

fn static_quality_explanation(
    index: &impl RankedIndexReader,
    doc_id: DocId,
) -> Vec<StaticQualityContribution> {
    let mut parts = Vec::with_capacity(10);
    if let Some(doc) = index.document(doc_id) {
        doc.quality_signals
            .visit_prior(|signal, value, contribution| {
                parts.push(StaticQualityContribution {
                    signal: signal.to_owned(),
                    value,
                    contribution,
                })
            });
    }
    parts
}

#[cfg(test)]
mod tests {
    use repo_reaper_index::InvertedIndex;
    use repo_reaper_query::AnalyzedQuery;
    use repo_reaper_tokenizer::{Config, n_gram_transform};
    use rust_stemmers::{Algorithm, Stemmer};

    use crate::RankingAlgo;

    #[test]
    fn every_ranker_accounts_for_the_final_score_and_missing_terms() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::write(
            root.join("alpha.rs"),
            "pub fn alpha_beta() { alpha(); beta(); }",
        )
        .unwrap();
        std::fs::write(root.join("test_alpha.js"), "alpha beta alpha\n").unwrap();
        std::fs::write(root.join("z.yaml"), "unused: value\n").unwrap();
        let config = Config {
            n_grams: 1,
            stemmer: Stemmer::create(Algorithm::English),
            stop_words: Default::default(),
        };
        let text = "\"alpha beta\" alpha absent";
        let close = |a: f64, b: f64| (a - b).abs() <= (1.0 + a.abs()) * 1e-12;
        let fielded = InvertedIndex::new_fielded(root, &config, Some(root));
        let flat = InvertedIndex::new(root, |s| n_gram_transform(s, &config), Some(root));
        for name in [
            "code",
            "bm25",
            "bm25f",
            "bm25-proximity",
            "cosim",
            "tfidf",
            "ql",
            "ql-jm",
        ] {
            let algo: RankingAlgo = name.parse().unwrap();
            let (index, query) = if algo.needs_fielded_index() {
                (&fielded, AnalyzedQuery::new_code_search(text, &config))
            } else {
                (&flat, AnalyzedQuery::new(text, &config))
            };
            let rankings = algo.rank_with_explanations(index, &query, 10).unwrap();
            for hit in rankings.results {
                let e = hit.explanation;
                let sum = e.terms.iter().map(|t| t.contribution).sum::<f64>()
                    + e.positional_bonus
                    + e.static_quality.iter().map(|s| s.contribution).sum::<f64>();
                assert!(close(hit.score.score, sum), "{name}: {sum} {e:?}");
                for t in &e.terms {
                    if !t.matched_fields.is_empty() {
                        let fields = t.matched_fields.iter().map(|f| f.contribution).sum();
                        assert!(close(t.contribution, fields), "{name}: {t:?}");
                    }
                }
                if name.starts_with("ql") {
                    assert!(
                        e.terms
                            .iter()
                            .any(|t| t.term_frequency == 0 && t.contribution < 0.0)
                    );
                }
            }
        }
    }
}
