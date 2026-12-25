//! Choosing a ranking algorithm, running it and reading its results.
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
//! use repo_reaper_ranking::scorer::RankingAlgo;
//!
//! let index = build_index(&[("a.txt", "lock"), ("b.txt", "lock lock lock")], IndexMode::Plain);
//! let algo: RankingAlgo = "bm25".parse()?;
//! let hits = algo.rank(&index, &AnalyzedQuery::new("lock", &config), 1).unwrap();
//! assert_eq!(hits.0[0].doc_path, Path::new("b.txt"));
//! # Ok::<(), String>(())
//! ```

use std::{path::PathBuf, str::FromStr};

use repo_reaper_postings::PostingList;
use repo_reaper_query::{AnalyzedQuery, QueryTerm};
use repo_reaper_reader::{IndexMode, RankedIndexReader};
use repo_reaper_types::Term;

use crate::{
    BM25, BM25F, BM25FHyperParams, BM25HyperParams, CosineSimilarity, ProximityConfig,
    QueryLikelihood, QueryLikelihoodParams, ScoreAccumulator, TFIDF,
    selection::{self, Candidate},
};

/// A list of scored documents.
///
/// [`RankingAlgo::rank`] returns it best first. [`RankingAlgorithm::score`] returns it unsorted. Displays
/// one [`Score`] per line.
///
/// ```
/// use repo_reaper_ranking::{Score, Scored};
///
/// let scored = Scored(vec![
///     Score { doc_path: "src/lock.rs".into(), score: 2.5 },
///     Score { doc_path: "src/heap.rs".into(), score: 1.0 },
/// ]);
/// assert_eq!(scored.to_string(), "Path: src/lock.rs Score: 2.5\nPath: src/heap.rs Score: 1\n");
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Scored(pub Vec<Score>);

impl std::fmt::Display for Scored {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut output = String::new();

        self.0.iter().for_each(|score| {
            output.push_str(&format!("{}\n", score));
        });

        write!(f, "{}", output)
    }
}

/// One document's path and score.
///
/// ```
/// use repo_reaper_ranking::Score;
///
/// let score = Score { doc_path: "src/lock.rs".into(), score: 2.5 };
/// assert_eq!(score.to_string(), "Path: src/lock.rs Score: 2.5");
/// ```
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Score {
    /// Path as stored in the index, usually relative to the indexed root.
    pub doc_path: PathBuf,
    /// Higher is better. Comparable only within one query, algorithm and index. Query likelihood scores are
    /// usually negative.
    pub score: f64,
}

impl std::fmt::Display for Score {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Path: {} Score: {}", self.doc_path.display(), self.score)
    }
}

/// A ranking algorithm and its settings.
///
/// Parses from a name, with default settings: `code`, `cosim`, `bm25`, `bm25f`, `bm25-proximity` (or
/// `proximity`), `ql` (or `ql-dirichlet`, `query-likelihood`), `ql-jm` (or `jelinek-mercer`) and `tfidf`.
/// Names are case-sensitive.
///
/// ```
/// use repo_reaper_ranking::RankingAlgo;
///
/// let algo: RankingAlgo = "bm25".parse()?;
/// assert!(matches!(algo, RankingAlgo::BM25(params) if params.k1 == 1.2));
///
/// let error = "bm26".parse::<RankingAlgo>().unwrap_err();
/// assert_eq!(error, "bm26 is not a valid ranking algorithm");
/// # Ok::<(), String>(())
/// ```
#[derive(Debug, Clone)]
pub enum RankingAlgo {
    /// Field evidence tuned for code search, from short names to pasted issue descriptions.
    Code,
    /// Angle between query and document TF-IDF vectors. See [`CosineSimilarity`].
    CosineSimilarity,
    /// Term frequency, rarity and document length. See [`BM25`].
    BM25(BM25HyperParams),
    /// BM25 with a weight for each field. See [`BM25F`].
    BM25F(BM25FHyperParams),
    /// BM25 plus a bonus for phrases and nearby terms. See [`ProximityConfig`].
    BM25Proximity(BM25HyperParams, ProximityConfig),
    /// Probability of the query under each document's language model. Scores every document, even without a
    /// match. See [`QueryLikelihood`].
    QueryLikelihood(QueryLikelihoodParams),
    /// Length-normalized term frequency times rarity. See [`TFIDF`].
    TFIDF,
}

/// Scores documents for a whole query. Implemented by [`RankingAlgo`].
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
/// use repo_reaper_ranking::{RankingAlgorithm, Score, Scored};
/// use repo_reaper_reader::RankedIndexReader;
///
/// /// Prefers shorter files, whatever the query.
/// struct Shortest;
///
/// impl RankingAlgorithm for Shortest {
///     fn score<I: RankedIndexReader + Sync>(&self, index: &I, _: &AnalyzedQuery) -> Scored {
///         let score = |doc: &repo_reaper_documents::DocumentMetadata| Score {
///             doc_path: doc.path.clone(),
///             score: -(doc.token_length as f64),
///         };
///         Scored(index.documents().into_iter().map(score).collect())
///     }
/// }
///
/// let index = build_index(&[("a.txt", "one two three")], IndexMode::Plain);
/// let scored = Shortest.score(&index, &AnalyzedQuery::new("any", &config));
/// assert_eq!(scored.0[0].score, -3.0);
/// ```
pub trait RankingAlgorithm {
    /// Returns the score of each candidate document for `query`.
    ///
    /// The trait promises no order. [`RankingAlgo`] returns all candidates unsorted and leaves out the static
    /// file prior that [`RankingAlgo::rank`] adds.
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
    /// use repo_reaper_ranking::{RankingAlgo, RankingAlgorithm};
    ///
    /// let index = build_index(&[("a.txt", "token"), ("b.txt", "lock")], IndexMode::Plain);
    /// let query = AnalyzedQuery::new("token", &config);
    /// let raw = RankingAlgo::TFIDF.score(&index, &query).0;
    /// let ranked = RankingAlgo::TFIDF.rank(&index, &query, 10).unwrap().0;
    ///
    /// assert_eq!(raw.len(), 1);
    /// let id = index.doc_id(&raw[0].doc_path).unwrap();
    /// let prior = index.document(id).unwrap().quality_signals.prior_score();
    /// assert_eq!(ranked[0].score, raw[0].score + prior);
    /// ```
    fn score<I>(&self, index: &I, query: &AnalyzedQuery) -> Scored
    where
        I: RankedIndexReader + Sync;
}

/// Scores documents one query term at a time.
///
/// A ranker calls [`score`](Self::score) once for each term with postings, then reads the totals.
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
/// use repo_reaper_postings::PostingList;
/// use repo_reaper_query::QueryTerm;
/// use repo_reaper_ranking::{ScoreAccumulator, Scorer};
/// use repo_reaper_reader::RankedIndexReader;
/// use repo_reaper_types::Term;
///
/// /// Counts how many distinct query terms a document contains.
/// struct Coverage;
///
/// impl Scorer for Coverage {
///     fn score<I: RankedIndexReader + Sync, P: PostingList + Sync>(
///         &self,
///         _: &I,
///         _: &AnalyzedQuery,
///         _: &Term,
///         _: QueryTerm,
///         documents: &P,
///         scores: &mut ScoreAccumulator,
///     ) {
///         documents.iter().for_each(|(id, _)| scores.add(id, 1.0));
///     }
/// }
///
/// let index = build_index(&[("a.txt", "red blue"), ("b.txt", "red red")], IndexMode::Plain);
/// let query = AnalyzedQuery::new("red blue", &config);
/// let mut scores = ScoreAccumulator::default();
/// for (term, info) in query.terms() {
///     if let Some(postings) = index.get_postings(term) {
///         Coverage.score(&index, &query, term, *info, postings, &mut scores);
///     }
/// }
/// let score = |path: &str| *scores.get(&index.doc_id(Path::new(path)).unwrap()).unwrap();
/// assert_eq!((score("a.txt"), score("b.txt")), (2.0, 1.0));
/// ```
pub trait Scorer: Send + Sync {
    /// Adds one term's contribution to `scores` for each document in `documents`.
    ///
    /// `documents` must be the postings of `term`, and `query_term` its entry in `query`.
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
    /// use repo_reaper_ranking::{BM25, BM25HyperParams, ScoreAccumulator, Scorer};
    ///
    /// let index = build_index(&[("a.txt", "lock lock"), ("b.txt", "lock heap")], IndexMode::Plain);
    /// let query = AnalyzedQuery::new("lock", &config);
    /// let (term, info) = query.terms().next().unwrap();
    /// let postings = index.get_postings(term).unwrap();
    ///
    /// let mut scores = ScoreAccumulator::default();
    /// let bm25 = BM25 { hyper_params: BM25HyperParams::default() };
    /// bm25.score(&index, &query, term, *info, postings, &mut scores);
    ///
    /// let score = |path: &str| scores.get(&index.doc_id(Path::new(path)).unwrap()).unwrap();
    /// assert!(score("a.txt") > score("b.txt"));
    /// ```
    fn score<I, P>(
        &self,
        index: &I,
        query: &AnalyzedQuery,
        term: &Term,
        query_term: QueryTerm,
        documents: &P,
        scores: &mut ScoreAccumulator,
    ) where
        I: RankedIndexReader + Sync,
        P: PostingList + Sync;
}

impl RankingAlgorithm for RankingAlgo {
    fn score<I: RankedIndexReader + Sync>(&self, index: &I, query: &AnalyzedQuery) -> Scored {
        Scored(
            self.candidates(index, query, None)
                .into_iter()
                .map(Candidate::into_score)
                .collect(),
        )
    }
}

fn score_with<'a, S: Scorer, I: RankedIndexReader + Sync>(
    scorer: S,
    index: &'a I,
    query: &AnalyzedQuery,
) -> Vec<Candidate<'a>> {
    let longest = query
        .terms()
        .map(|(term, _)| index.doc_freq(term))
        .max()
        .unwrap_or(0);
    let lists = query
        .terms()
        .filter_map(|entry| index.postings(entry.0).map(|list| (entry, list)));
    score_lists(scorer, index, query, longest, lists)
}

fn score_lists<'a, 'q, P: PostingList + Sync>(
    scorer: impl Scorer,
    index: &'a (impl RankedIndexReader + Sync),
    query: &'q AnalyzedQuery,
    longest: usize,
    lists: impl Iterator<Item = ((&'q Term, &'q QueryTerm), P)>,
) -> Vec<Candidate<'a>> {
    if longest == 0 {
        return Vec::new();
    }
    let mut scores = ScoreAccumulator::with_hint(index.num_docs(), longest);
    for ((term, info), documents) in lists {
        scorer.score(index, query, term, *info, &documents, &mut scores);
    }
    scores
        .into_iter()
        .filter_map(|(id, score)| {
            index
                .document(id)
                .map(|metadata| Candidate { metadata, score })
        })
        .collect()
}

impl RankingAlgo {
    fn candidates<'a, I: RankedIndexReader + Sync>(
        &self,
        index: &'a I,
        query: &AnalyzedQuery,
        top_n: Option<usize>,
    ) -> Vec<Candidate<'a>> {
        let rows = match self {
            Self::Code => return crate::code::candidates(index, query, top_n),
            Self::CosineSimilarity => {
                score_with(CosineSimilarity::prepare(index, query), index, query)
            }
            Self::BM25(params) => score_with(
                BM25 {
                    hyper_params: params.clone(),
                },
                index,
                query,
            ),
            Self::BM25F(params) => score_with(
                BM25F {
                    hyper_params: params.clone(),
                },
                index,
                query,
            ),
            Self::BM25Proximity(params, config) => {
                let bm = BM25 {
                    hyper_params: params.clone(),
                };
                if let Some(k) = top_n
                    && let Some(selected) =
                        crate::proximity::ranked_pair(index, query, &bm, config, k)
                {
                    return selected;
                }
                let terms = crate::proximity::window_terms(index, query, config);
                let mut scores = if terms.is_empty() {
                    score_with(bm, index, query)
                } else {
                    // Score in query order before sorting the lists by rarity.
                    let longest = terms.iter().map(PostingList::len).max().unwrap_or(0);
                    score_lists(bm, index, query, longest, query.terms().zip(&terms))
                };
                if scores.is_empty() {
                    return selection::finish(scores, top_n);
                }
                let prepared = crate::proximity::prepare_resolved(index, query, config, terms);
                if !prepared.is_empty() {
                    let mut scratch = crate::proximity::Scratch::default();
                    for candidate in &mut scores {
                        candidate.score +=
                            prepared.bonus(candidate.metadata.id, config, &mut scratch);
                    }
                }
                scores
            }
            Self::QueryLikelihood(params) => QueryLikelihood {
                params: params.clone(),
            }
            .candidates(index, query),
            Self::TFIDF => score_with(TFIDF, index, query),
        };
        selection::finish(rows, top_n)
    }

    /// Returns up to `top_n` documents, best first, with equal scores in ascending path order.
    ///
    /// Scores include a static prior for file quality, of at most 1.10 and possibly negative. Returns `None`
    /// rather than an empty list: when the query has no terms, `top_n` is zero or no document qualifies.
    /// [`QueryLikelihood`](Self::QueryLikelihood) scores every document, so a term without matches still
    /// returns results.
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
    ///     &[("b.txt", "lock"), ("a.txt", "lock"), ("c.txt", "lock lock"), ("d.txt", "heap")],
    ///     IndexMode::Plain,
    /// );
    /// let algo = RankingAlgo::BM25(Default::default());
    ///
    /// let hits = algo.rank(&index, &AnalyzedQuery::new("lock", &config), 2).unwrap().0;
    /// let paths: Vec<_> = hits.iter().map(|hit| &hit.doc_path).collect();
    /// assert_eq!(paths, [Path::new("c.txt"), Path::new("a.txt")]); // a.txt ties with b.txt
    ///
    /// assert_eq!(algo.rank(&index, &AnalyzedQuery::new("absent", &config), 2), None);
    /// ```
    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.rank", level = "info", skip_all, fields(terms = query.len(), documents = index.num_docs(), top_n = top_n)))]
    pub fn rank<I: RankedIndexReader + Sync>(
        &self,
        index: &I,
        query: &AnalyzedQuery,
        top_n: usize,
    ) -> Option<Scored> {
        if query.is_empty() || top_n == 0 {
            return None;
        }
        let candidates = self.candidates(index, query, Some(top_n));
        if candidates.is_empty() {
            return None;
        }
        Some(Scored(
            candidates.into_iter().map(Candidate::into_score).collect(),
        ))
    }

    /// Ranks twice, widening the query with terms from the first round's top results.
    ///
    /// The first round keeps `feedback_docs` results. Up to `feedback_terms` of their terms join the query for
    /// the second round, which returns up to `top_n` results. See [`crate::feedback`] for how terms are picked.
    /// Returns `None` if either round finds nothing, which includes `feedback_docs` being zero.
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
    ///     &[("auth_session.txt", "unrelated"), ("session.txt", "renew")],
    ///     IndexMode::Lexical,
    /// );
    /// let query = AnalyzedQuery::new_code_search("auth", &config);
    /// assert_eq!(RankingAlgo::Code.rank(&index, &query, 10).unwrap().0.len(), 1);
    ///
    /// // "session" comes from the first result's name and finds the second file.
    /// let hits = RankingAlgo::Code.rank_with_feedback(&index, &query, 10, 1, 5).unwrap().0;
    /// assert_eq!(hits[0].doc_path, Path::new("auth_session.txt"));
    /// assert_eq!(hits[1].doc_path, Path::new("session.txt"));
    /// ```
    pub fn rank_with_feedback<I>(
        &self,
        index: &I,
        query: &AnalyzedQuery,
        top_n: usize,
        feedback_docs: usize,
        feedback_terms: usize,
    ) -> Option<Scored>
    where
        I: crate::feedback::FeedbackTermSource + Sync,
    {
        let seed = self.rank(index, query, feedback_docs)?;
        let expanded =
            crate::feedback::expand_query_with_feedback(index, query, &seed.0, feedback_terms);

        self.rank(index, &expanded, top_n)
    }

    /// Returns whether the algorithm uses per-field evidence or positions, which a plain index lacks.
    ///
    /// On a plain index such an algorithm still runs, but without that evidence.
    ///
    /// ```
    /// use repo_reaper_ranking::RankingAlgo;
    ///
    /// assert!(RankingAlgo::Code.needs_fielded_index());
    /// assert!(!RankingAlgo::TFIDF.needs_fielded_index());
    /// ```
    pub fn needs_fielded_index(&self) -> bool {
        self.index_mode() != IndexMode::Plain
    }

    /// Returns the cheapest index mode that supplies everything the algorithm uses.
    ///
    /// ```
    /// use repo_reaper_ranking::{BM25FHyperParams, RankingAlgo};
    /// use repo_reaper_reader::IndexMode;
    ///
    /// let bm25f = RankingAlgo::BM25F(BM25FHyperParams::code_search_defaults());
    /// assert_eq!(bm25f.index_mode(), IndexMode::Ranked);
    /// assert_eq!(RankingAlgo::Code.index_mode(), IndexMode::Lexical);
    /// assert_eq!(RankingAlgo::TFIDF.index_mode(), IndexMode::Plain);
    /// ```
    pub fn index_mode(&self) -> IndexMode {
        match self {
            Self::Code => IndexMode::Lexical,
            Self::BM25F(_) | Self::BM25Proximity(_, _) => IndexMode::Ranked,
            _ => IndexMode::Plain,
        }
    }
}

impl FromStr for RankingAlgo {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "code" => Ok(Self::Code),
            "cosim" => Ok(RankingAlgo::CosineSimilarity),
            "bm25" => Ok(RankingAlgo::BM25(BM25HyperParams::default())),
            "bm25f" => Ok(RankingAlgo::BM25F(BM25FHyperParams::code_search_defaults())),
            "bm25-proximity" | "proximity" => Ok(RankingAlgo::BM25Proximity(
                BM25HyperParams::default(),
                ProximityConfig::default(),
            )),
            "ql" | "ql-dirichlet" | "query-likelihood" => Ok(RankingAlgo::QueryLikelihood(
                QueryLikelihoodParams::dirichlet_defaults(),
            )),
            "ql-jm" | "jelinek-mercer" => Ok(RankingAlgo::QueryLikelihood(
                QueryLikelihoodParams::jelinek_mercer_defaults(),
            )),
            "tfidf" => Ok(RankingAlgo::TFIDF),
            _ => Err(format!("{} is not a valid ranking algorithm", s)),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::{HashMap, HashSet},
        path::{Path, PathBuf},
        sync::atomic::{AtomicUsize, Ordering},
    };

    use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
    use repo_reaper_documents::DocumentMetadata;
    use repo_reaper_index::InvertedIndex;
    use repo_reaper_postings::{OwnedPostingList, PostingList, TermDocument};
    use repo_reaper_query::AnalyzedQuery;
    use repo_reaper_reader::RankedIndexReader;
    use repo_reaper_tokenizer::Config;
    use repo_reaper_types::{DocId, DocumentField, FileType, Term};
    use rust_stemmers::{Algorithm, Stemmer};

    use super::{BM25FHyperParams, BM25HyperParams, ProximityConfig, RankingAlgo};

    quickcheck::quickcheck! {
        fn phrase_score_matches_per_file_explanation(samples: Vec<u8>, variant: u8) -> bool {
            use std::{collections::BTreeMap, sync::OnceLock};
            use repo_reaper_reader::IndexMode;
            static CONFIG: OnceLock<Config> = OnceLock::new();
            let config = CONFIG.get_or_init(test_config);
            let phrases: &[&[&str]] = &[
                &["red blue red blue"], &["blue red"], &["red"], &["blue"],
                &["red", "blue"], &["red red red"], &["red green blue"], &["green"],
            ];
            let sources = samples.iter().take(16).enumerate().map(|(i,&s)| {
                let text = phrases[usize::from(s) % phrases.len()];
                (PathBuf::from(format!("{i}.text")), text.to_vec())
            }).collect::<BTreeMap<_,_>>();
            let mut index = InvertedIndex::from_documents(&[]);
            index.add_regions(&sources, config, IndexMode::Lexical, None);
            let cases = [
                r#"green "red blue""#, r#"green "blue red""#, r#"green "red red""#,
                r#""green missing" "red blue""#, r#""blue red" "red blue""#,
                r#""red green blue""#, r#""red blue""#, r#""blue missing""#,
            ];
            let query = AnalyzedQuery::new_code_search(cases[usize::from(variant) % cases.len()], config);
            let mut expected = HashSet::new();
            for (term, _) in query.terms() {
                if let Some(list) = RankedIndexReader::postings(&index, term) {
                    expected.extend(list.iter().map(|(id, _)| id));
                }
            }
            let Some(ranked) = RankingAlgo::Code.rank_with_explanations(&index, &query, 16)
                else { return expected.is_empty() };
            ranked.results.len() == expected.len() && ranked.results.iter().all(|row| {
                let ex = &row.explanation;
                let base = ex.terms.iter().map(|t| t.contribution).sum::<f64>();
                let prior = ex.static_quality.iter().map(|t| t.contribution).sum::<f64>();
                (row.score.score - base - prior - ex.positional_bonus).abs() < 1e-9
            })
        }

        fn selection_matches_full_sort(raw: Vec<u8>, cutoff: u8) -> bool {
            use super::RankingAlgorithm;

            let rows: Vec<_> = raw.into_iter().enumerate().rev()
                .map(|(id, freq)| (format!("f{id}.rs"), [("key", u32::from(freq % 7) + 1), ("filler", 2)]))
                .collect();
            let input: Vec<_> = rows.iter().map(|(path,terms)| (path.as_str(), terms.as_slice())).collect();
            let index = InvertedIndex::from_documents(&input);
            let query = AnalyzedQuery::from_frequencies("key", HashMap::from([(Term("key".to_owned()), 1)]));
            let ranker = RankingAlgo::BM25(BM25HyperParams::default());
            let mut reference = ranker.score(&index, &query).0;
            for row in &mut reference {
                let id = index.doc_id(&row.doc_path).unwrap();
                row.score += index.document(id).unwrap().quality_signals.prior_score();
            }
            reference.sort_by(|a,b| b.score.total_cmp(&a.score).then_with(|| a.doc_path.cmp(&b.doc_path)));
            let k = usize::from(cutoff) % (rows.len() + 2);
            reference.truncate(k);
            ranker.rank(&index, &query, k).map(|s| s.0).unwrap_or_default() == reference
        }
    }

    #[test]
    fn code_search_explains_the_actual_score_and_honors_weights() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["src/parser.unseen", "tests/parser.unseen", "docs/parser.md"] {
            write_temp_file(dir.path(), name, "class parseRequest { parseRequest() }");
        }
        let config = test_config();
        let index = InvertedIndex::new_fielded(dir.path(), &config, Some(dir.path()));
        let ranker = RankingAlgo::Code;
        let query = AnalyzedQuery::new_code_search("parseRequest", &config);
        let result = ranker.rank_with_explanations(&index, &query, 5).unwrap();
        assert_eq!(
            result.results[0].score.doc_path,
            Path::new("src/parser.unseen")
        );
        for row in result.results {
            let ex = row.explanation;
            let mut total: f64 = ex.static_quality.iter().map(|e| e.contribution).sum();
            for term in ex.terms {
                let sum: f64 = term.matched_fields.iter().map(|f| f.contribution).sum();
                assert!((term.contribution - sum).abs() < 1e-9);
                total += term.contribution;
            }
            assert!((row.score.score - total).abs() < 1e-9);
        }
        let weighted = |weight| {
            let query = AnalyzedQuery::from_weights(
                "parseRequest",
                HashMap::from([(Term("parserequest".to_owned()), weight)]),
            );
            ranker
                .rank_with_explanations(&index, &query, 1)
                .unwrap()
                .results[0]
                .explanation
                .terms[0]
                .contribution
        };
        assert!((weighted(0.25) * 4.0 - weighted(1.0)).abs() < 1e-9);
    }

    #[test]
    fn complete_names_reward_content_only_and_keep_partial_results() {
        let dir = tempfile::tempdir().unwrap();
        for (path, content) in [
            ("src/partial.dsl", "clear quota clear quota clear quota"),
            ("src/clearQuota.dsl", "unrelated"),
            ("src/command.dsl", "clearQuota"),
            ("src/labels.dsl", "ΔΟΚΙΜΗ_ΚΛΕΙΔΙ"),
        ] {
            write_temp_file(dir.path(), path, content);
        }
        let config = test_config();
        let index = InvertedIndex::new_fielded(dir.path(), &config, Some(dir.path()));
        let search = |text| {
            RankingAlgo::Code
                .rank_with_explanations(&index, &AnalyzedQuery::new_code_search(text, &config), 10)
                .unwrap()
                .results
        };
        let literal = search(" clearQuota ");
        let call = search("clearQuota()");
        assert_eq!(literal.len(), 3);
        assert_eq!(literal[0].score.doc_path, Path::new("src/command.dsl"));
        for row in literal {
            let previous = call
                .iter()
                .find(|r| r.score.doc_path == row.score.doc_path)
                .unwrap();
            let ex = &row.explanation;
            if row.score.doc_path == Path::new("src/command.dsl") {
                let mass: f64 = ex.terms.iter().map(|t| t.idf * t.query_weight).sum();
                assert!((row.score.score - previous.score.score - 5.0 * mass).abs() < 1e-9);
            } else {
                assert_eq!(row.score, previous.score);
                assert_eq!(ex.terms, previous.explanation.terms);
            }
        }
        assert!(search("ΔΟΚΙΜΗ_ΚΛΕΙΔΙ")[0].score.score > search("ΔΟΚΙΜΗ_ΚΛΕΙΔΙ()")[0].score.score);
        assert_eq!(
            search("clearUnknown")[0].score,
            search("clearUnknown()")[0].score
        );
    }

    #[test]
    fn a_whole_phrase_gets_one_credit_regardless_of_frequency() {
        let dir = tempfile::tempdir().unwrap();
        for n in 1..=3 {
            write_temp_file(dir.path(), &format!("{n}.dsl"), &"quota warning ".repeat(n));
        }
        let config = test_config();
        let index = InvertedIndex::new_fielded(dir.path(), &config, Some(dir.path()));
        for (query, factor) in [
            (r#" "quota warning" "#, 5.0),
            (r#" "quota warning" undefined"#, 0.0),
        ] {
            let query = AnalyzedQuery::new_code_search(query, &config);
            let results = RankingAlgo::Code
                .rank_with_explanations(&index, &query, 3)
                .unwrap()
                .results;
            assert_eq!(results.len(), 3);
            for row in results {
                let ex = row.explanation;
                let mass: f64 = ex.terms.iter().map(|t| t.idf * t.query_weight).sum();
                let repeat = if row.score.doc_path == Path::new("1.dsl") {
                    2.0
                } else {
                    4.0
                };
                assert_eq!(ex.positional_bonus, repeat + factor * mass);
            }
        }
    }

    #[test]
    fn code_search_rewards_the_requested_role_and_adjacent_words() {
        let dir = tempfile::tempdir().unwrap();
        for (name, text) in [
            ("a.dsl", "open store here close"),
            ("b.dsl", "open close store here"),
            ("tests/sample.dsl", "open store here close"),
        ] {
            write_temp_file(dir.path(), name, text);
        }
        let config = test_config();
        let index = InvertedIndex::new_fielded(dir.path(), &config, Some(dir.path()));
        let search = |text| {
            RankingAlgo::Code
                .rank_with_explanations(&index, &AnalyzedQuery::new_code_search(text, &config), 3)
                .unwrap()
        };
        let phrase = search("\"open close\"");
        assert_eq!(phrase.results[0].score.doc_path, Path::new("b.dsl"));
        let best = &phrase.results[0].explanation;
        let mass: f64 = best.terms.iter().map(|t| t.idf * t.query_weight).sum();
        assert_eq!(best.positional_bonus, 2.0 + 5.0 * mass);
        assert_eq!(phrase.results[1].explanation.positional_bonus, 0.0);
        let mixed = search(r#""open close" store"#);
        assert_eq!(mixed.results[0].explanation.positional_bonus, 2.0);
        let tests = search("tests store");
        assert_eq!(
            tests.results[0].score.doc_path,
            Path::new("tests/sample.dsl")
        );
    }

    #[test]
    fn opening_matches_require_an_issue_and_complete_source() {
        use std::collections::BTreeMap;

        let config = test_config();
        let mut index = InvertedIndex::from_documents(&[]);
        let sources = BTreeMap::from([
            (
                PathBuf::from("a.dsl"),
                vec![format!("{}needle", "x ".repeat(32))],
            ),
            (
                PathBuf::from("z.dsl"),
                vec![format!("{}needle x", "x ".repeat(31))],
            ),
        ]);
        index.add_regions(
            &sources,
            &config,
            repo_reaper_reader::IndexMode::Lexical,
            None,
        );
        let rank = |text, complete: bool| {
            let mut query = AnalyzedQuery::new_code_search(text, &config);
            if !complete {
                query.restrict_to_explicit_phrases();
            }
            RankingAlgo::Code
                .rank_with_explanations(&index, &query, 2)
                .unwrap()
                .results
        };
        for (text, complete) in [("needle", true), ("needle\nreproduction", false)] {
            let rows = rank(text, complete);
            assert_eq!(rows[0].score.score, rows[1].score.score);
            assert_eq!(rows[0].score.doc_path, Path::new("a.dsl"));
        }
        let rows = rank("needle\nreproduction", true);
        assert_eq!(rows[0].score.doc_path, Path::new("z.dsl"));
        let early = &rows[0].explanation.terms[0];
        let late = &rows[1].explanation.terms[0];
        let diff = early.query_weight * early.idf / 4.0;
        assert!((early.contribution - late.contribution - diff).abs() < 1e-10);
        assert_eq!(early.matched_fields.len(), 1);
        assert_eq!(early.contribution, early.matched_fields[0].contribution);
        assert!((rows[0].score.score - rows[1].score.score - diff).abs() < 1e-10);
    }

    #[test]
    fn nearby_heading_words_use_content_and_respect_source_boundaries() {
        use std::collections::BTreeMap;

        use repo_reaper_reader::IndexMode;
        let mut config = test_config();
        let mut index = InvertedIndex::from_documents(&[]);
        let mut sources = BTreeMap::from([
            (
                PathBuf::from("close.dsl"),
                vec!["quota worker x x x x x x x x"],
            ),
            (
                PathBuf::from("edge.dsl"),
                vec!["worker x x x x x x x quota x"],
            ),
            (
                PathBuf::from("far.dsl"),
                vec!["quota x x x x x x x x worker"],
            ),
            (PathBuf::from("separate.dsl"), vec!["quota", "worker"]),
        ]);
        sources
            .extend((0..28).map(|i| (PathBuf::from(format!("extra{i}.dsl")), vec!["data only"])));
        index.add_regions(&sources, &config, IndexMode::Lexical, None);
        let search = |text, cfg: &Config| {
            RankingAlgo::Code
                .rank_with_explanations(&index, &AnalyzedQuery::new_code_search(text, cfg), 10)
                .unwrap()
                .results
        };
        for text in ["quota worker", "quota worker\nstack \"data only\""] {
            let rows = search(text, &config);
            for row in &rows {
                let ex = &row.explanation;
                let base = ex.terms.iter().map(|t| t.contribution).sum::<f64>();
                let prior = ex
                    .static_quality
                    .iter()
                    .map(|t| t.contribution)
                    .sum::<f64>();
                let expected = match row.score.doc_path.to_str().unwrap() {
                    "close.dsl" => 4.0 / 17.0,
                    "edge.dsl" => 4.0 / 24.0,
                    _ => 0.0,
                };
                assert!((base * expected - ex.positional_bonus).abs() < 1e-9);
                assert!((base + ex.positional_bonus + prior - row.score.score).abs() < 1e-9);
            }
            assert_eq!(rows[0].score.doc_path, Path::new("close.dsl"));
            assert_eq!(rows[1].score.doc_path, Path::new("edge.dsl"));
        }
        let quoted = search("\"quota worker\"", &config);
        let best = &quoted[0].explanation;
        let mass: f64 = best.terms.iter().map(|t| t.idf * t.query_weight).sum();
        assert_eq!(best.positional_bonus, 2.0 + 5.0 * mass);
        assert!(
            quoted[1..]
                .iter()
                .all(|r| r.explanation.positional_bonus == 0.0)
        );
        assert!(
            search("data only", &config)
                .iter()
                .all(|r| r.explanation.positional_bonus == 0.0)
        );
        config.stop_words.insert("worker".to_owned());
        assert!(
            search("quota worker", &config)
                .iter()
                .all(|r| r.explanation.positional_bonus == 0.0)
        );
    }

    #[test]
    fn code_term_budget_keeps_salient_terms_and_deterministic_ties() {
        let terms = (0..220).map(|i| format!("term_{i}")).collect::<Vec<_>>();
        let fields: Vec<_> = terms.iter().map(|term| (term.as_str(), 1)).collect();
        let index = InvertedIndex::from_documents(&[("path.xyz", &fields)]);
        let query = AnalyzedQuery::from_frequencies(
            format!("{}\n{}", terms.last().unwrap(), terms.join(" ")),
            terms.iter().map(|word| (Term(word.clone()), 1)).collect(),
        );
        let run = || {
            RankingAlgo::Code
                .rank_with_explanations(&index, &query, 1)
                .unwrap()
        };
        let first = run();
        assert_eq!(first, run());
        let evidence = &first.results[0].explanation.terms;
        assert_eq!(evidence.len(), 128);
        assert!(
            evidence
                .iter()
                .any(|row| row.term == *terms.last().unwrap())
        );
        assert!(evidence.windows(2).all(|pair| pair[0].term < pair[1].term));
    }

    struct OwnedPostingsReader {
        reads: AtomicUsize,
        postings: HashMap<Term, OwnedPostingList>,
        documents: HashMap<DocId, DocumentMetadata>,
    }

    impl RankedIndexReader for OwnedPostingsReader {
        type Postings<'a> = OwnedPostingList;

        fn postings(&self, term: &Term) -> Option<Self::Postings<'_>> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            self.postings.get(term).cloned()
        }

        fn documents(&self) -> Vec<&DocumentMetadata> {
            self.documents.values().collect()
        }

        fn document(&self, id: DocId) -> Option<&DocumentMetadata> {
            self.documents.get(&id)
        }

        fn doc_id(&self, path: &Path) -> Option<DocId> {
            self.documents
                .iter()
                .find_map(|(doc_id, metadata)| (metadata.path == path).then_some(*doc_id))
        }

        fn document_norm(&self, _: DocId) -> Option<f64> {
            None
        }

        fn num_docs(&self) -> usize {
            self.documents.len()
        }

        fn avg_doc_length(&self) -> f64 {
            let total = self
                .documents
                .values()
                .map(|metadata| metadata.token_length)
                .sum::<usize>();
            total as f64 / self.documents.len() as f64
        }

        fn avg_field_length(&self, _: DocumentField) -> f64 {
            0.0
        }

        fn doc_freq(&self, term: &Term) -> usize {
            self.postings.get(term).map_or(0, |postings| postings.len())
        }

        fn total_token_count(&self) -> u64 {
            self.documents
                .values()
                .map(|metadata| metadata.token_length as u64)
                .sum()
        }

        fn vocabulary_size(&self) -> usize {
            self.postings.len()
        }

        fn collection_frequency(&self, term: &Term) -> usize {
            self.postings.get(term).map_or(0, |postings| {
                postings
                    .iter()
                    .map(|(_, term_doc)| term_doc.term_freq())
                    .sum()
            })
        }
    }

    fn index() -> InvertedIndex {
        InvertedIndex::from_documents(&[
            ("rust.rs", &[("rust", 5), ("code", 1)]),
            ("code.rs", &[("rust", 1), ("code", 5)]),
        ])
    }

    fn query_with_weights(rust: f64, code: f64) -> AnalyzedQuery {
        AnalyzedQuery::from_weights(
            "weighted query",
            HashMap::from([
                (Term("rust".to_string()), rust),
                (Term("code".to_string()), code),
            ]),
        )
    }

    #[test]
    fn proximity_reuses_owned_lists_without_reordering_term_scores() {
        use super::RankingAlgorithm;
        let config = test_config();
        // Query order differs from posting frequency order. Repeated
        // contents exercise tied cutoffs on both selection paths.
        let files = (0..44)
            .map(|i| {
                let text = match i % 4 {
                    0 => "blue red gold",
                    1 => "red blue",
                    2 => "blue gold gold blue red red",
                    _ => "blue",
                };
                (PathBuf::from(format!("{i}.txt")), vec![text])
            })
            .collect();
        let mut index = InvertedIndex::from_documents(&[]);
        index.add_regions(&files, &config, repo_reaper_reader::IndexMode::Ranked, None);
        let reader = OwnedPostingsReader {
            reads: AtomicUsize::new(0),
            postings: index
                .postings_iter()
                .map(|(t, p)| (t.clone(), p.clone()))
                .collect(),
            documents: index.documents().map(|m| (m.id, m.clone())).collect(),
        };
        for (third, weight, boost) in [
            ("gold", 1.0, 0.75),
            ("gold", f64::from_bits(1), -0.17),
            ("gold", f64::MAX, 0.25),
            ("gold", 2.0, f64::MAX),
            ("missing", 1.0, 1.0),
        ] {
            let query = AnalyzedQuery::from_weights(
                "probe",
                HashMap::from([
                    (Term("blue".into()), weight),
                    (Term("red".into()), 0.27),
                    (Term(third.into()), 0.13),
                ]),
            );
            let params = ProximityConfig {
                window: 2,
                proximity_boost: boost,
                ..Default::default()
            };
            let mut expected = bm25().score(&index, &query).0;
            for row in &mut expected {
                let id = index.doc_id(&row.doc_path).unwrap();
                row.score += crate::proximity::positional_bonus(&index, &query, id, &params);
            }
            let ranker = RankingAlgo::BM25Proximity(Default::default(), params);
            let bits = |r: &super::Score| (r.doc_path.clone(), r.score.to_bits());
            reader.reads.store(0, Ordering::Relaxed);
            let raw = ranker.score(&reader, &query);
            assert!(raw.0.iter().map(bits).eq(expected.iter().map(bits)));
            if third == "gold" {
                assert_eq!(reader.reads.load(Ordering::Relaxed), query.len());
            }
            for row in &mut expected {
                let id = index.doc_id(&row.doc_path).unwrap();
                row.score += index.document(id).unwrap().quality_signals.prior_score();
            }
            expected.sort_unstable_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then(a.doc_path.cmp(&b.doc_path))
            });
            for k in [0, 1, 3, 32, 33, usize::MAX] {
                let ranked = ranker.rank(&reader, &query, k);
                assert_eq!(ranked.is_none(), k == 0);
                let rows = ranked.into_iter().flat_map(|r| r.0);
                assert!(
                    rows.map(|r| bits(&r)).eq(expected.iter().take(k).map(bits)),
                    "k={k}"
                );
            }
        }
    }

    #[test]
    fn deleted_metadata_does_not_shift_phrase_credit() {
        let config = test_config();
        let dir = tempfile::tempdir().unwrap();
        for (name, text) in [
            ("a.dsl", "alpha"),
            ("b.dsl", "alpha token"),
            ("c.dsl", "alpha beta"),
        ] {
            write_temp_file(dir.path(), name, text);
        }
        let index = InvertedIndex::new_fielded(dir.path(), &config, Some(dir.path()));
        let query = AnalyzedQuery::new_code_search(r#"token "alpha beta""#, &config);
        let postings = query
            .terms()
            .filter_map(|(term, _)| {
                let list = RankedIndexReader::postings(&index, term)?;
                Some((
                    term.clone(),
                    list.iter().map(|(id, p)| (id, p.clone())).collect(),
                ))
            })
            .collect();
        let documents = RankedIndexReader::documents(&index)
            .into_iter()
            .filter(|doc| doc.path != Path::new("a.dsl"))
            .map(|doc| (doc.id, doc.clone()))
            .collect();
        let reader = OwnedPostingsReader {
            reads: AtomicUsize::new(0),
            postings,
            documents,
        };
        let rows = RankingAlgo::Code
            .rank_with_explanations(&reader, &query, 10)
            .unwrap()
            .results;
        assert_eq!(rows.len(), 2);
        for row in rows {
            let expected = if row.score.doc_path == Path::new("c.dsl") {
                2.0
            } else {
                0.0
            };
            let ex = row.explanation;
            let base = ex.terms.iter().map(|t| t.contribution).sum::<f64>();
            let prior = ex
                .static_quality
                .iter()
                .map(|t| t.contribution)
                .sum::<f64>();
            assert!((row.score.score - base - prior - expected).abs() < 1e-9);
        }
    }

    fn bm25() -> RankingAlgo {
        RankingAlgo::BM25(BM25HyperParams { k1: 1.2, b: 0.75 })
    }

    fn test_config() -> Config {
        Config {
            n_grams: 1,
            stemmer: Stemmer::create(Algorithm::English),
            stop_words: stop_words::get(stop_words::LANGUAGE::English)
                .par_iter()
                .map(|word| word.to_string())
                .collect::<HashSet<String>>(),
        }
    }

    fn write_temp_file(dir: &Path, name: &str, content: &str) {
        let path = dir.join(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, content).unwrap();
    }

    #[test]
    fn title_matches_an_entire_file_stem_once() {
        use repo_reaper_query::QueryIntent;
        let dir = tempfile::tempdir().unwrap();
        let files = ["PARSER.odd", "parser-core.odd", "client.odd", "ΔΕΛΤΑ.odd"];
        for file in files {
            write_temp_file(dir.path(), file, "parser δελτα consumer");
        }
        let index = InvertedIndex::new_fielded(dir.path(), &test_config(), Some(dir.path()));
        let scores = |text: &str, term: &str| {
            let query = AnalyzedQuery::from_weights_with_intent(
                text,
                QueryIntent::Identifier,
                HashMap::from([(Term(term.to_owned()), 1.0)]),
            );
            let explained = RankingAlgo::Code
                .rank_with_explanations(&index, &query, 10)
                .unwrap();
            explained
                .results
                .into_iter()
                .map(|row| {
                    let ex = row.explanation;
                    let terms: f64 = ex.terms.iter().map(|term| term.contribution).sum();
                    let prior: f64 = ex.static_quality.iter().map(|flag| flag.contribution).sum();
                    assert!((row.score.score - terms - prior).abs() < 1e-9);
                    (row.score.doc_path, terms)
                })
                .collect::<HashMap<_, _>>()
        };
        for (word, name) in [("parser", files[0]), ("δελτα", files[3])] {
            let plain = scores(word, word);
            let long = scores(&format!("\n{word} {word} failed on startup"), word);
            for (path, score) in plain {
                let factor = if path == Path::new(name) {
                    4.0 / 3.0
                } else {
                    1.0
                };
                assert!((long[&path] - score * factor).abs() < 1e-9, "{path:?}");
            }
        }
    }

    #[test]
    fn ranking_uses_reader_trait_with_owned_posting_lists() {
        let rust = Term("rust".to_string());
        let first = DocId::from_u32(0);
        let second = DocId::from_u32(1);
        let reader = OwnedPostingsReader {
            reads: AtomicUsize::new(0),
            postings: HashMap::from([(
                rust.clone(),
                OwnedPostingList::new(vec![
                    (first, TermDocument::unfielded(2, 2)),
                    (second, TermDocument::unfielded(2, 1)),
                ]),
            )]),
            documents: HashMap::from([
                (
                    first,
                    DocumentMetadata {
                        id: first,
                        path: PathBuf::from("first.rs"),
                        token_length: 2,
                        file_size_bytes: 10,
                        file_type: FileType::Rust,
                        field_lengths: Default::default(),
                        field_spans: Vec::new(),
                        features: Vec::new(),
                        quality_signals: Default::default(),
                    },
                ),
                (
                    second,
                    DocumentMetadata {
                        id: second,
                        path: PathBuf::from("second.rs"),
                        token_length: 2,
                        file_size_bytes: 10,
                        file_type: FileType::Rust,
                        field_lengths: Default::default(),
                        field_spans: Vec::new(),
                        features: Vec::new(),
                        quality_signals: Default::default(),
                    },
                ),
            ]),
        };
        let query = AnalyzedQuery::from_frequencies("rust", HashMap::from([(rust, 1)]));

        let ranked = bm25().rank(&reader, &query, 2).unwrap();

        assert_eq!(ranked.0[0].doc_path, PathBuf::from("first.rs"));
    }

    #[test]
    fn bm25_query_weights_change_ranking_order() {
        let index = index();
        let rust_weighted = query_with_weights(4.0, 1.0);
        let code_weighted = query_with_weights(1.0, 4.0);

        let rust_top = bm25().rank(&index, &rust_weighted, 1).unwrap().0;
        let code_top = bm25().rank(&index, &code_weighted, 1).unwrap().0;

        assert_eq!(rust_top[0].doc_path, PathBuf::from("rust.rs"));
        assert_eq!(code_top[0].doc_path, PathBuf::from("code.rs"));
    }

    #[test]
    fn tfidf_query_weights_change_ranking_order() {
        let index = index();
        let rust_weighted = query_with_weights(4.0, 1.0);
        let code_weighted = query_with_weights(1.0, 4.0);

        let rust_top = RankingAlgo::TFIDF
            .rank(&index, &rust_weighted, 1)
            .unwrap()
            .0;
        let code_top = RankingAlgo::TFIDF
            .rank(&index, &code_weighted, 1)
            .unwrap()
            .0;

        assert_eq!(rust_top[0].doc_path, PathBuf::from("rust.rs"));
        assert_eq!(code_top[0].doc_path, PathBuf::from("code.rs"));
    }

    #[test]
    fn bm25_explanations_include_terms_fields_and_contributions() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(
            dir.path(),
            "src/inverted_index.rs",
            "fn unrelated() { let value = \"needle\"; }",
        );

        let index = InvertedIndex::new_fielded(dir.path(), &test_config(), Some(dir.path()));
        let query = AnalyzedQuery::from_weights(
            "inverted index",
            HashMap::from([(Term("inverted_index".to_string()), 1.0)]),
        );

        let explanations = bm25().rank_with_explanations(&index, &query, 1).unwrap();
        let result = explanations.results.first().unwrap();
        let term = result.explanation.terms.first().unwrap();

        assert_eq!(
            result.score.doc_path,
            PathBuf::from("src/inverted_index.rs")
        );
        assert_eq!(term.term, "inverted_index");
        assert_eq!(term.document_frequency, 1);
        assert!(term.idf > 0.0);
        assert!(term.contribution > 0.0);
        assert!(
            term.matched_fields
                .iter()
                .any(|field| field.field == DocumentField::FileName)
        );
        assert!(
            term.matched_fields
                .iter()
                .any(|field| field.field == DocumentField::RelativePath)
        );
        assert_eq!(result.explanation.final_score, result.score.score);
    }

    #[test]
    fn static_quality_prior_can_penalize_generated_matches() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(dir.path(), "src/lib.rs", "needle");
        write_temp_file(
            dir.path(),
            "vendor/generated/client.rs",
            "// generated\nneedle needle",
        );

        let index = InvertedIndex::new_fielded(dir.path(), &test_config(), Some(dir.path()));
        let query = AnalyzedQuery::new_code_search("needle", &test_config());

        let ranked = RankingAlgo::BM25F(BM25FHyperParams::code_search_defaults())
            .rank(&index, &query, 2)
            .unwrap()
            .0;

        assert_eq!(ranked[0].doc_path, PathBuf::from("src/lib.rs"));
    }

    #[test]
    fn explanations_include_static_quality_and_intent() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(
            dir.path(),
            "src/main.rs",
            "fn main() { println!(\"needle\"); }",
        );

        let index = InvertedIndex::new_fielded(dir.path(), &test_config(), Some(dir.path()));
        let query = AnalyzedQuery::new_code_search("needle", &test_config());

        let explanations = RankingAlgo::BM25F(BM25FHyperParams::code_search_defaults())
            .rank_with_explanations(&index, &query, 1)
            .unwrap();
        let explanation = &explanations.results[0].explanation;

        assert_eq!(explanation.query_intent, query.intent());
        assert!(
            explanation
                .static_quality
                .iter()
                .any(|signal| signal.signal == "entry_point" && signal.contribution > 0.0)
        );
    }

    #[test]
    fn quoted_phrase_requires_adjacent_terms_in_one_field() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(dir.path(), "phrase.rs", "// mean average precision");
        write_temp_file(dir.path(), "split.rs", "// mean average\nfn precision() {}");

        let index = InvertedIndex::new_fielded(dir.path(), &test_config(), Some(dir.path()));
        let query = AnalyzedQuery::new_code_search("\"mean average precision\"", &test_config());
        let phrase = query.phrases().first().unwrap();

        let phrase_doc = index.doc_id(Path::new("phrase.rs")).unwrap();
        let split_doc = index.doc_id(Path::new("split.rs")).unwrap();

        assert_eq!(
            crate::proximity::phrase_match_count(&index, phrase_doc, phrase),
            1
        );
        assert_eq!(
            crate::proximity::phrase_match_count(&index, split_doc, phrase),
            0
        );
    }

    #[test]
    fn proximity_score_promotes_near_terms_over_far_terms() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(dir.path(), "near.rs", "// alpha beta gamma");
        write_temp_file(
            dir.path(),
            "far.rs",
            "// alpha filler filler filler filler filler filler beta gamma",
        );

        let index = InvertedIndex::new_fielded(dir.path(), &test_config(), Some(dir.path()));
        let query = AnalyzedQuery::new_code_search("alpha gamma", &test_config());
        let ranking = RankingAlgo::BM25Proximity(
            BM25HyperParams { k1: 1.2, b: 0.75 },
            ProximityConfig {
                window: 4,
                phrase_boost: 0.0,
                proximity_boost: 10.0,
            },
        )
        .rank(&index, &query, 2)
        .unwrap()
        .0;

        assert_eq!(ranking[0].doc_path, PathBuf::from("near.rs"));
    }

    #[test]
    fn phrase_count_uses_each_source_occurrence_once_and_skips_fragment_joins() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(dir.path(), "joins.rs", "// alpha\nfn x() {}\n// beta");
        write_temp_file(
            dir.path(),
            "pairs.rs",
            "// alpha beta\nconst S: &str = \"alpha beta\";",
        );
        let config = test_config();
        let index = InvertedIndex::new_fielded(dir.path(), &config, Some(dir.path()));
        let query = AnalyzedQuery::new_code_search("\"alpha beta\"", &config);
        let count = |path: &str| {
            let id = index.doc_id(Path::new(path)).unwrap();
            crate::proximity::phrase_match_count(&index, id, &query.phrases()[0])
        };
        assert_eq!(count("joins.rs"), 0);
        assert_eq!(count("pairs.rs"), 2);
    }

    #[test]
    fn phrase_matching_does_not_cross_documents() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(dir.path(), "alpha.rs", "// alpha");
        write_temp_file(dir.path(), "beta.rs", "// beta");

        let index = InvertedIndex::new_fielded(dir.path(), &test_config(), Some(dir.path()));
        let query = AnalyzedQuery::new_code_search("\"alpha beta\"", &test_config());
        let phrase = query.phrases().first().unwrap();

        for metadata in index.documents() {
            assert_eq!(
                crate::proximity::phrase_match_count(&index, metadata.id, phrase),
                0
            );
        }
    }
}
