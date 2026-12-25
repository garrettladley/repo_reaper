use repo_reaper_postings::{PostingList, TermDocument};
use repo_reaper_query::{AnalyzedQuery, QueryIntent};
use repo_reaper_reader::{RankedIndexReader, idf};
use repo_reaper_types::{DocId, DocumentField, Term};

use crate::{
    BM25, BM25F, BM25FHyperParams, BM25HyperParams, CosineSimilarity, QueryLikelihood, RankingAlgo,
    TFIDF,
};

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ScoredWithExplanations {
    pub results: Vec<ScoreWithExplanation>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ScoreWithExplanation {
    pub score: super::Score,
    pub explanation: ScoreExplanation,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ScoreExplanation {
    pub final_score: f64,
    pub positional_bonus: f64,
    pub query_intent: QueryIntent,
    pub terms: Vec<TermExplanation>,
    pub static_quality: Vec<StaticQualityContribution>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct TermExplanation {
    pub term: String,
    pub provenance: String,
    pub query_weight: f64,
    pub term_frequency: usize,
    pub document_frequency: usize,
    pub idf: f64,
    pub matched_fields: Vec<FieldContribution>,
    pub contribution: f64,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct StaticQualityContribution {
    pub signal: String,
    pub value: f64,
    pub contribution: f64,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct FieldContribution {
    pub field: DocumentField,
    pub term_frequency: usize,
    pub field_length: usize,
    pub field_weight: f64,
    pub contribution: f64,
}

impl RankingAlgo {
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
