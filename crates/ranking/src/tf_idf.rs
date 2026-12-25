use repo_reaper_postings::PostingList;
use repo_reaper_query::{AnalyzedQuery, QueryTerm};
use repo_reaper_reader::{RankedIndexReader, idf};
use repo_reaper_types::Term;

use crate::{ScoreAccumulator, scorer::Scorer};

pub struct TFIDF;

impl TFIDF {
    #[inline]
    pub(crate) fn contribution(
        weight: f64,
        posting: &repo_reaper_postings::TermDocument,
        idf: f64,
    ) -> f64 {
        let tf = posting.term_freq() as f64 / posting.length() as f64;
        weight * tf * idf
    }
}

impl Scorer for TFIDF {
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
        let idf = idf(index.num_docs(), documents.len());

        documents.iter().for_each(|(doc_id, term_doc)| {
            scores.add(doc_id, Self::contribution(query_term.weight, term_doc, idf));
        });
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, path::PathBuf};

    use repo_reaper_index::InvertedIndex;
    use repo_reaper_query::AnalyzedQuery;
    use repo_reaper_types::Term;

    use super::TFIDF;
    use crate::{ScoreAccumulator, scorer::Scorer};

    fn index_from(docs: &[(&str, &[(&str, u32)])]) -> InvertedIndex {
        InvertedIndex::from_documents(docs)
    }

    fn score_for_path(index: &InvertedIndex, scores: &ScoreAccumulator, path: &str) -> f64 {
        let doc_id = index.doc_id(PathBuf::from(path).as_path()).unwrap();
        *scores.get(&doc_id).unwrap()
    }

    #[test]
    fn higher_term_density_scores_higher() {
        // density = term_freq / doc_length
        let index = index_from(&[
            ("dense.rs", &[("rust", 5), ("other", 1)]),
            ("sparse.rs", &[("rust", 1), ("other", 10)]),
        ]);
        let term = Term("rust".to_string());
        let query = AnalyzedQuery::from_frequencies("rust", HashMap::from([(term.clone(), 1)]));
        let mut scores = ScoreAccumulator::default();

        let docs = index.get_postings(&term).unwrap();
        TFIDF.score(
            &index,
            &query,
            &term,
            *query.terms().next().unwrap().1,
            docs,
            &mut scores,
        );

        let dense = score_for_path(&index, &scores, "dense.rs");
        let sparse = score_for_path(&index, &scores, "sparse.rs");
        assert!(
            dense > sparse,
            "higher term density should score higher: dense={dense}, sparse={sparse}"
        );
    }

    #[test]
    fn scores_are_positive() {
        let index = index_from(&[("a.rs", &[("rust", 3)])]);
        let term = Term("rust".to_string());
        let query = AnalyzedQuery::from_frequencies("rust", HashMap::from([(term.clone(), 1)]));
        let mut scores = ScoreAccumulator::default();

        let docs = index.get_postings(&term).unwrap();
        TFIDF.score(
            &index,
            &query,
            &term,
            *query.terms().next().unwrap().1,
            docs,
            &mut scores,
        );

        let score = score_for_path(&index, &scores, "a.rs");
        assert!(score > 0.0, "TF-IDF score should be positive, got {score}");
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
        TFIDF.score(
            &index,
            &low_query,
            &term,
            *low_query.terms().next().unwrap().1,
            docs,
            &mut low_scores,
        );

        let mut high_scores = ScoreAccumulator::default();
        TFIDF.score(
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
