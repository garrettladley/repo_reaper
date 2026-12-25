//! Query likelihood: how probable the query is under each document's language model.
//!
//! Smoothing mixes in the whole collection's term frequencies, so a document that lacks a query term is
//! penalized rather than ruled out.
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
//! use repo_reaper_ranking::{RankingAlgo, query_likelihood::QueryLikelihoodParams};
//!
//! let index = build_index(&[("a.txt", "token token"), ("b.txt", "lock lock")], IndexMode::Plain);
//! let algo = RankingAlgo::QueryLikelihood(QueryLikelihoodParams::jelinek_mercer_defaults());
//! let hits = algo.rank(&index, &AnalyzedQuery::new("token", &config), 10).unwrap().0;
//!
//! // b.txt has no "token" but still gets a finite score.
//! assert_eq!(hits[0].doc_path, Path::new("a.txt"));
//! assert_eq!(hits[1].doc_path, Path::new("b.txt"));
//! assert!(hits[1].score.is_finite());
//! ```

use repo_reaper_postings::PostingList;
use repo_reaper_query::AnalyzedQuery;
use repo_reaper_reader::RankedIndexReader;
use repo_reaper_types::{DocId, Term};

use crate::{Scored, selection::Candidate};

/// Settings for query likelihood ranking.
///
/// ```
/// use repo_reaper_ranking::{QueryLikelihoodParams, QueryLikelihoodSmoothing};
///
/// let params = QueryLikelihoodParams {
///     smoothing: QueryLikelihoodSmoothing::JelinekMercer { lambda: 0.2 },
/// };
/// assert_eq!(params, QueryLikelihoodParams::jelinek_mercer_defaults());
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct QueryLikelihoodParams {
    /// How to mix document and collection frequencies.
    pub smoothing: QueryLikelihoodSmoothing,
}

impl QueryLikelihoodParams {
    /// Returns Dirichlet smoothing with `mu` set to 1,500 tokens.
    ///
    /// ```
    /// use repo_reaper_ranking::{QueryLikelihoodParams, QueryLikelihoodSmoothing};
    ///
    /// let params = QueryLikelihoodParams::dirichlet_defaults();
    /// assert_eq!(params.smoothing, QueryLikelihoodSmoothing::Dirichlet { mu: 1_500.0 });
    /// ```
    pub fn dirichlet_defaults() -> Self {
        Self {
            smoothing: QueryLikelihoodSmoothing::Dirichlet { mu: 1_500.0 },
        }
    }

    /// Returns Jelinek-Mercer smoothing with `lambda` set to 0.2, so the document counts for 80 percent.
    ///
    /// ```
    /// use repo_reaper_ranking::{QueryLikelihoodParams, QueryLikelihoodSmoothing};
    ///
    /// let params = QueryLikelihoodParams::jelinek_mercer_defaults();
    /// assert_eq!(params.smoothing, QueryLikelihoodSmoothing::JelinekMercer { lambda: 0.2 });
    /// ```
    pub fn jelinek_mercer_defaults() -> Self {
        Self {
            smoothing: QueryLikelihoodSmoothing::JelinekMercer { lambda: 0.2 },
        }
    }
}

/// How to estimate a term's probability from its document and the whole collection.
///
/// Below, `tf` counts the term in the document, `len` is the document's length in tokens and `background`
/// is the term's share of all tokens in the collection.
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
/// use repo_reaper_ranking::{QueryLikelihood, QueryLikelihoodParams, QueryLikelihoodSmoothing};
/// use repo_reaper_types::Term;
///
/// let index = build_index(&[("a.txt", "token token"), ("b.txt", "lock lock")], IndexMode::Plain);
/// let id = index.doc_id(Path::new("a.txt")).unwrap();
/// let probability = |smoothing| {
///     let model = QueryLikelihood { params: QueryLikelihoodParams { smoothing } };
///     model.smoothed_term_probability(&index, id, &Term("token".into()))
/// };
///
/// // "token" is all of a.txt and half of the collection.
/// let mixed = probability(QueryLikelihoodSmoothing::JelinekMercer { lambda: 0.5 });
/// assert_eq!(mixed, 0.75); // 0.5 * 2/2 + 0.5 * 2/4
/// let padded = probability(QueryLikelihoodSmoothing::Dirichlet { mu: 2.0 });
/// assert_eq!(padded, 0.75); // (2 + 2 * 2/4) / (2 + 2)
/// ```
#[derive(Debug, Clone, PartialEq)]
pub enum QueryLikelihoodSmoothing {
    /// A fixed mix: `(1 - lambda) * tf / len + lambda * background`.
    JelinekMercer {
        /// Share given to the collection, from 0.0 to 1.0.
        lambda: f64,
    },
    /// A mix that trusts longer documents more: `(tf + mu * background) / (len + mu)`.
    Dirichlet {
        /// Weight of the collection, as a number of pseudo-tokens added to each document.
        mu: f64,
    },
}

/// Scores documents by the log probability that their language model generates the query.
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
/// use repo_reaper_ranking::{QueryLikelihood, QueryLikelihoodParams};
///
/// let index = build_index(&[("a.txt", "token token"), ("b.txt", "lock lock")], IndexMode::Plain);
/// let model = QueryLikelihood { params: QueryLikelihoodParams::dirichlet_defaults() };
/// let scores = model.score(&index, &AnalyzedQuery::new("token", &config)).0;
/// let score = |path: &str| scores.iter().find(|s| s.doc_path == Path::new(path)).unwrap().score;
/// assert!(score("a.txt") > score("b.txt"));
/// ```
pub struct QueryLikelihood {
    /// Smoothing used for every term.
    pub params: QueryLikelihoodParams,
}

impl QueryLikelihood {
    /// Returns a score for every document in the index, including those that match no query term.
    ///
    /// Each score is the sum of query weight times the natural log of the smoothed probability, so it is at
    /// most zero. Results are in the index's document order, not ranked, and have no static file prior. Use
    /// [`RankingAlgo::rank`](crate::RankingAlgo::rank) for a sorted list.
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
    /// use repo_reaper_ranking::{QueryLikelihood, QueryLikelihoodParams, QueryLikelihoodSmoothing};
    ///
    /// let index = build_index(&[("a.txt", "token token"), ("b.txt", "lock lock")], IndexMode::Plain);
    /// let model = QueryLikelihood {
    ///     params: QueryLikelihoodParams {
    ///         smoothing: QueryLikelihoodSmoothing::JelinekMercer { lambda: 0.5 },
    ///     },
    /// };
    /// let scores = model.score(&index, &AnalyzedQuery::new("token", &config)).0;
    ///
    /// assert_eq!(scores.len(), 2);
    /// let missing = scores.iter().find(|s| s.doc_path == Path::new("b.txt")).unwrap();
    /// assert_eq!(missing.score, 0.25_f64.ln()); // 0.5 * 0/2 + 0.5 * 2/4
    /// ```
    pub fn score<I>(&self, index: &I, query: &AnalyzedQuery) -> Scored
    where
        I: RankedIndexReader,
    {
        Scored(
            self.candidates(index, query)
                .into_iter()
                .map(Candidate::into_score)
                .collect(),
        )
    }

    pub(crate) fn candidates<'a>(
        &self,
        index: &'a impl RankedIndexReader,
        query: &AnalyzedQuery,
    ) -> Vec<Candidate<'a>> {
        let terms: Vec<_> = query
            .terms()
            .map(|(term, info)| {
                (
                    info.weight,
                    collection_probability(index, term),
                    index.postings(term),
                )
            })
            .collect();
        index
            .documents()
            .into_iter()
            .map(|metadata| {
                let length = metadata.token_length as f64;
                let score = terms
                    .iter()
                    .map(|(weight, background, postings)| {
                        let tf = postings
                            .as_ref()
                            .and_then(|list| list.get(metadata.id))
                            .map_or(0.0, |posting| posting.term_freq() as f64);
                        weight * self.smooth(tf, length, *background).ln()
                    })
                    .sum();
                Candidate { metadata, score }
            })
            .collect()
    }

    /// Returns the probability of `term` in one document's smoothed language model.
    ///
    /// The result is always positive, so its logarithm is finite. A term absent from the collection gets a
    /// small background probability. An unknown `doc_id` is treated as an empty document.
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
    /// use repo_reaper_ranking::{QueryLikelihood, QueryLikelihoodParams, QueryLikelihoodSmoothing};
    /// use repo_reaper_types::Term;
    ///
    /// let index = build_index(&[("a.txt", "token token"), ("b.txt", "lock lock")], IndexMode::Plain);
    /// let model = QueryLikelihood {
    ///     params: QueryLikelihoodParams {
    ///         smoothing: QueryLikelihoodSmoothing::JelinekMercer { lambda: 0.5 },
    ///     },
    /// };
    /// let id = index.doc_id(Path::new("a.txt")).unwrap();
    /// let probability = |term: &str| model.smoothed_term_probability(&index, id, &Term(term.into()));
    /// assert_eq!(probability("token"), 0.75); // 0.5 * 2/2 + 0.5 * 2/4
    /// assert_eq!(probability("lock"), 0.25); // 0.5 * 0/2 + 0.5 * 2/4
    /// assert!(probability("absent") > 0.0);
    /// ```
    pub fn smoothed_term_probability(
        &self,
        index: &impl RankedIndexReader,
        doc_id: DocId,
        term: &Term,
    ) -> f64 {
        let tf = index
            .postings(term)
            .and_then(|documents| {
                documents
                    .get(doc_id)
                    .map(|term_doc| term_doc.term_freq() as f64)
            })
            .unwrap_or(0.0);
        let doc_len = index
            .document(doc_id)
            .map_or(0.0, |metadata| metadata.token_length as f64);
        self.smooth(tf, doc_len, collection_probability(index, term))
    }

    fn smooth(&self, tf: f64, doc_len: f64, collection_probability: f64) -> f64 {
        match self.params.smoothing {
            QueryLikelihoodSmoothing::JelinekMercer { lambda } => {
                let document_probability = if doc_len == 0.0 { 0.0 } else { tf / doc_len };
                (1.0 - lambda) * document_probability + lambda * collection_probability
            }
            QueryLikelihoodSmoothing::Dirichlet { mu } => {
                (tf + mu * collection_probability) / (doc_len + mu)
            }
        }
        .max(f64::MIN_POSITIVE)
    }
}

fn collection_probability(index: &impl RankedIndexReader, term: &Term) -> f64 {
    let total_tokens = index.total_token_count() as f64;
    if total_tokens == 0.0 {
        return f64::MIN_POSITIVE;
    }

    let collection_frequency = index.collection_frequency(term) as f64;
    if collection_frequency > 0.0 {
        return collection_frequency / total_tokens;
    }

    1.0 / (total_tokens + index.vocabulary_size() as f64 + 1.0)
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, path::PathBuf};

    use repo_reaper_index::InvertedIndex;
    use repo_reaper_query::AnalyzedQuery;
    use repo_reaper_types::Term;

    use super::{QueryLikelihood, QueryLikelihoodParams, QueryLikelihoodSmoothing};
    use crate::RankingAlgo;

    fn index() -> InvertedIndex {
        InvertedIndex::from_documents(&[
            ("rare.rs", &[("rare", 3), ("common", 1)]),
            ("common.rs", &[("common", 6)]),
            ("missing.rs", &[("other", 4)]),
        ])
    }

    fn query(term: &str) -> AnalyzedQuery {
        AnalyzedQuery::from_frequencies(term, HashMap::from([(Term(term.to_string()), 1)]))
    }

    #[test]
    fn missing_terms_are_smoothed() {
        let index = index();
        let doc_id = index.doc_id(PathBuf::from("rare.rs").as_path()).unwrap();
        let scorer = QueryLikelihood {
            params: QueryLikelihoodParams::dirichlet_defaults(),
        };

        let probability = scorer.smoothed_term_probability(
            &index,
            doc_id,
            &Term("not_in_collection".to_string()),
        );

        assert!(probability > 0.0);
    }

    #[test]
    fn rare_term_ranks_matching_document_first() {
        let ranking = RankingAlgo::QueryLikelihood(QueryLikelihoodParams::dirichlet_defaults())
            .rank(&index(), &query("rare"), 3)
            .unwrap()
            .0;

        assert_eq!(ranking[0].doc_path, PathBuf::from("rare.rs"));
    }

    #[test]
    fn common_term_prefers_document_with_more_common_evidence() {
        let ranking = RankingAlgo::QueryLikelihood(QueryLikelihoodParams::dirichlet_defaults())
            .rank(&index(), &query("common"), 3)
            .unwrap()
            .0;

        assert_eq!(ranking[0].doc_path, PathBuf::from("common.rs"));
    }

    #[test]
    fn jelinek_mercer_lambda_controls_background_smoothing() {
        let index = index();
        let doc_id = index.doc_id(PathBuf::from("missing.rs").as_path()).unwrap();
        let term = Term("rare".to_string());
        let low_background = QueryLikelihood {
            params: QueryLikelihoodParams {
                smoothing: QueryLikelihoodSmoothing::JelinekMercer { lambda: 0.1 },
            },
        };
        let high_background = QueryLikelihood {
            params: QueryLikelihoodParams {
                smoothing: QueryLikelihoodSmoothing::JelinekMercer { lambda: 0.9 },
            },
        };

        let low = low_background.smoothed_term_probability(&index, doc_id, &term);
        let high = high_background.smoothed_term_probability(&index, doc_id, &term);

        assert!(high > low);
    }

    #[test]
    fn dirichlet_mu_controls_background_smoothing() {
        let index = index();
        let doc_id = index.doc_id(PathBuf::from("missing.rs").as_path()).unwrap();
        let term = Term("rare".to_string());
        let low_mu = QueryLikelihood {
            params: QueryLikelihoodParams {
                smoothing: QueryLikelihoodSmoothing::Dirichlet { mu: 100.0 },
            },
        };
        let high_mu = QueryLikelihood {
            params: QueryLikelihoodParams {
                smoothing: QueryLikelihoodSmoothing::Dirichlet { mu: 10_000.0 },
            },
        };

        let low = low_mu.smoothed_term_probability(&index, doc_id, &term);
        let high = high_mu.smoothed_term_probability(&index, doc_id, &term);

        assert!(high > low);
    }

    #[test]
    fn prepared_scores_match_individual_lookups_for_both_smoothers() {
        let index = index();
        let query = AnalyzedQuery::from_frequencies(
            "rare common absent",
            HashMap::from([
                (Term("rare".into()), 2),
                (Term("common".into()), 1),
                (Term("absent".into()), 1),
            ]),
        );
        for params in [
            QueryLikelihoodParams::dirichlet_defaults(),
            QueryLikelihoodParams::jelinek_mercer_defaults(),
        ] {
            let algo = QueryLikelihood { params };
            for score in algo.score(&index, &query).0 {
                let id = index.doc_id(&score.doc_path).unwrap();
                let expected: f64 = query
                    .terms()
                    .map(|(term, info)| {
                        info.weight * algo.smoothed_term_probability(&index, id, term).ln()
                    })
                    .sum();
                assert_eq!(score.score, expected);
            }
        }
    }
}
