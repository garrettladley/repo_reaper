//! Okapi BM25 over whole documents, without field weights.
//!
//! ```
//! use repo_reaper_ranking::bm25::{BM25, BM25HyperParams};
//!
//! let bm25 = BM25 { hyper_params: BM25HyperParams::default() };
//! let score = |tf| bm25.score_term(1.0, 1.0, tf, 10.0, 10.0);
//!
//! // Repeating a term helps less each time.
//! assert!(score(2.0) > score(1.0));
//! assert!(score(2.0) - score(1.0) > score(3.0) - score(2.0));
//! ```

use repo_reaper_postings::PostingList;
use repo_reaper_query::{AnalyzedQuery, QueryTerm};
use repo_reaper_reader::{RankedIndexReader, idf};
use repo_reaper_types::Term;

use crate::{ScoreAccumulator, scorer::Scorer};

/// Tuning constants for BM25. Defaults to `k1 = 1.2` and `b = 0.75`.
///
/// ```
/// use repo_reaper_ranking::BM25HyperParams;
///
/// let params = BM25HyperParams { b: 0.0, ..Default::default() }; // ignore document length
/// assert_eq!(params.k1, 1.2);
/// ```
#[derive(Debug, Clone)]
pub struct BM25HyperParams {
    /// How slowly repeated occurrences saturate. A term's score approaches `k1 + 1` times its weight.
    pub k1: f64,
    /// Strength of length normalization, from 0.0 (none) to 1.0 (fully proportional to length).
    pub b: f64,
}

impl Default for BM25HyperParams {
    fn default() -> Self {
        Self { k1: 1.2, b: 0.75 }
    }
}

/// Scores each term by its frequency in a document, its rarity and the document's length.
///
/// ```
/// use repo_reaper_ranking::{BM25, BM25HyperParams};
///
/// let bm25 = BM25 { hyper_params: BM25HyperParams::default() };
/// let score = |doc_length| bm25.score_term(1.0, 1.0, 1.0, doc_length, 100.0);
///
/// // The same single match is stronger evidence in a shorter document.
/// assert!(score(50.0) > score(200.0));
/// ```
pub struct BM25 {
    /// Constants used for every term.
    pub hyper_params: BM25HyperParams,
}

impl Scorer for BM25 {
    fn score<I, P>(
        &self,
        index: &I,
        _: &AnalyzedQuery,
        _: &Term,
        query_term: QueryTerm,
        documents: &P,
        scores: &mut ScoreAccumulator,
    ) where
        I: RankedIndexReader + Sync,
        P: PostingList + Sync,
    {
        let avgdl = index.avg_doc_length();
        let num_docs = index.num_docs();

        let idf = idf(num_docs, documents.len());

        documents.iter().for_each(|(doc_id, term_doc)| {
            let tf = term_doc.term_freq() as f64;
            let doc_length = term_doc.length() as f64;
            let score = self.score_term(query_term.weight, idf, tf, doc_length, avgdl);

            scores.add(doc_id, score);
        });
    }
}

impl BM25 {
    /// Returns one query term's contribution to one document's score.
    ///
    /// `tf` counts the term in the document. `doc_length` and the collection average `avgdl` are in tokens.
    /// Returns 0.0 if `tf` or `avgdl` is zero.
    ///
    /// ```
    /// use repo_reaper_ranking::{BM25, BM25HyperParams};
    ///
    /// let bm25 = BM25 { hyper_params: BM25HyperParams::default() };
    ///
    /// // One occurrence in a document of average length scores exactly weight * idf.
    /// assert_eq!(bm25.score_term(1.0, 2.0, 1.0, 40.0, 40.0), 2.0);
    /// assert_eq!(bm25.score_term(1.0, 2.0, 0.0, 40.0, 40.0), 0.0);
    /// ```
    pub fn score_term(
        &self,
        query_weight: f64,
        idf: f64,
        tf: f64,
        doc_length: f64,
        avgdl: f64,
    ) -> f64 {
        if tf == 0.0 || avgdl == 0.0 {
            return 0.0;
        }

        query_weight * idf * (tf * (self.hyper_params.k1 + 1.0))
            / (tf
                + self.hyper_params.k1
                    * (1.0 - self.hyper_params.b + self.hyper_params.b * doc_length / avgdl))
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, path::PathBuf};

    use repo_reaper_index::InvertedIndex;
    use repo_reaper_query::AnalyzedQuery;
    use repo_reaper_types::Term;

    use super::{BM25, BM25HyperParams};
    use crate::{ScoreAccumulator, scorer::Scorer};

    fn index_from(docs: &[(&str, &[(&str, u32)])]) -> InvertedIndex {
        InvertedIndex::from_documents(docs)
    }

    fn score_for_path(index: &InvertedIndex, scores: &ScoreAccumulator, path: &str) -> f64 {
        let doc_id = index.doc_id(PathBuf::from(path).as_path()).unwrap();
        *scores.get(&doc_id).unwrap()
    }

    fn bm25() -> BM25 {
        BM25 {
            hyper_params: BM25HyperParams { k1: 1.2, b: 0.75 },
        }
    }

    #[test]
    fn higher_tf_scores_higher() {
        let index = index_from(&[
            ("high.rs", &[("rust", 10), ("other", 1)]),
            ("low.rs", &[("rust", 1), ("other", 1)]),
        ]);
        let term = Term("rust".to_string());
        let query = AnalyzedQuery::from_frequencies("rust", HashMap::from([(term.clone(), 1)]));
        let mut scores = ScoreAccumulator::default();

        let docs = index.get_postings(&term).unwrap();
        bm25().score(
            &index,
            &query,
            &term,
            *query.terms().next().unwrap().1,
            docs,
            &mut scores,
        );

        let high = score_for_path(&index, &scores, "high.rs");
        let low = score_for_path(&index, &scores, "low.rs");
        assert!(high > low, "higher tf should score higher: {high} vs {low}");
    }

    #[test]
    fn rarer_term_scores_higher_than_common() {
        let index = index_from(&[
            ("a.rs", &[("rare", 1), ("common", 1)]),
            ("b.rs", &[("common", 1)]),
            ("c.rs", &[("common", 1)]),
        ]);
        let query = AnalyzedQuery::from_frequencies(
            "rare common",
            HashMap::from([
                (Term("rare".to_string()), 1),
                (Term("common".to_string()), 1),
            ]),
        );

        let mut scores = ScoreAccumulator::default();
        for (term, query_term) in query.terms() {
            if let Some(docs) = index.get_postings(term) {
                bm25().score(&index, &query, term, *query_term, docs, &mut scores);
            }
        }

        let a = score_for_path(&index, &scores, "a.rs");
        let b = score_for_path(&index, &scores, "b.rs");
        assert!(
            a > b,
            "doc matching rare term should score higher: a={a}, b={b}"
        );
    }

    #[test]
    fn scores_are_positive() {
        let index = index_from(&[("a.rs", &[("rust", 3)])]);
        let term = Term("rust".to_string());
        let query = AnalyzedQuery::from_frequencies("rust", HashMap::from([(term.clone(), 1)]));
        let mut scores = ScoreAccumulator::default();

        let docs = index.get_postings(&term).unwrap();
        bm25().score(
            &index,
            &query,
            &term,
            *query.terms().next().unwrap().1,
            docs,
            &mut scores,
        );

        let score = score_for_path(&index, &scores, "a.rs");
        assert!(score > 0.0, "BM25 score should be positive, got {score}");
    }

    #[test]
    fn query_weight_scales_score() {
        let index = index_from(&[("a.rs", &[("rust", 3)])]);
        let term = Term("rust".to_string());
        let low_query = AnalyzedQuery::from_weights("rust", HashMap::from([(term.clone(), 1.0)]));
        let high_query =
            AnalyzedQuery::from_weights("rust^3", HashMap::from([(term.clone(), 3.0)]));
        let docs = index.get_postings(&term).unwrap();

        let mut low_scores = ScoreAccumulator::default();
        bm25().score(
            &index,
            &low_query,
            &term,
            *low_query.terms().next().unwrap().1,
            docs,
            &mut low_scores,
        );

        let mut high_scores = ScoreAccumulator::default();
        bm25().score(
            &index,
            &high_query,
            &term,
            *high_query.terms().next().unwrap().1,
            docs,
            &mut high_scores,
        );

        let low = score_for_path(&index, &low_scores, "a.rs");
        let high = score_for_path(&index, &high_scores, "a.rs");
        assert!(
            high > low,
            "higher query weight should increase score: {high} vs {low}"
        );
    }
}
