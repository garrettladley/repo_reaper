use repo_reaper_postings::PostingList;
use repo_reaper_query::AnalyzedQuery;
use repo_reaper_reader::RankedIndexReader;
use repo_reaper_types::{DocId, Term};

use crate::{Scored, selection::Candidate};

#[derive(Debug, Clone, PartialEq)]
pub struct QueryLikelihoodParams {
    pub smoothing: QueryLikelihoodSmoothing,
}

impl QueryLikelihoodParams {
    pub fn dirichlet_defaults() -> Self {
        Self {
            smoothing: QueryLikelihoodSmoothing::Dirichlet { mu: 1_500.0 },
        }
    }

    pub fn jelinek_mercer_defaults() -> Self {
        Self {
            smoothing: QueryLikelihoodSmoothing::JelinekMercer { lambda: 0.2 },
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum QueryLikelihoodSmoothing {
    JelinekMercer { lambda: f64 },
    Dirichlet { mu: f64 },
}

pub struct QueryLikelihood {
    pub params: QueryLikelihoodParams,
}

impl QueryLikelihood {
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
