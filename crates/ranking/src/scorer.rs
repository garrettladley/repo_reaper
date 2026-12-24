use std::{path::PathBuf, str::FromStr};

use repo_reaper_documents::DocumentMetadata;
use repo_reaper_index::{PostingList, RankedIndexReader, TermDocument, idf};
use repo_reaper_query::{AnalyzedQuery, QueryTerm};
use repo_reaper_types::{DocId, DocumentField, Term};

use crate::{
    BM25, BM25F, BM25FHyperParams, BM25HyperParams, CosineSimilarity, FieldContribution,
    ProximityConfig, QueryLikelihood, QueryLikelihoodParams, ScoreAccumulator, ScoreExplanation,
    ScoreWithExplanation, ScoredWithExplanations, StaticQualityContribution, TFIDF,
    TermExplanation,
};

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

#[derive(Debug, Clone, PartialEq)]
pub struct Score {
    pub doc_path: PathBuf,
    pub score: f64,
}

impl std::fmt::Display for Score {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Path: {} Score: {}", self.doc_path.display(), self.score)
    }
}

#[derive(Debug, Clone)]
pub enum RankingAlgo {
    Code,
    CosineSimilarity,
    BM25(BM25HyperParams),
    BM25F(BM25FHyperParams),
    BM25Proximity(BM25HyperParams, ProximityConfig),
    QueryLikelihood(QueryLikelihoodParams),
    TFIDF,
}

pub trait RankingAlgorithm {
    fn score<I>(&self, index: &I, query: &AnalyzedQuery) -> Scored
    where
        I: RankedIndexReader + Sync;
}

pub trait Scorer: Send + Sync {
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

pub(crate) struct Candidate<'a> {
    pub metadata: &'a DocumentMetadata,
    pub score: f64,
}

impl Candidate<'_> {
    fn compare(&self, other: &Self) -> std::cmp::Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.metadata.path.cmp(&other.metadata.path))
    }

    pub(crate) fn into_score(self) -> Score {
        Score {
            doc_path: self.metadata.path.clone(),
            score: self.score,
        }
    }
}

impl RankingAlgorithm for RankingAlgo {
    fn score<I: RankedIndexReader + Sync>(&self, index: &I, query: &AnalyzedQuery) -> Scored {
        Scored(
            self.candidates(index, query)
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
    if longest == 0 {
        return Vec::new();
    }
    let mut scores = ScoreAccumulator::with_hint(index.num_docs(), longest);
    for (term, info) in query.terms() {
        if let Some(documents) = index.postings(term) {
            scorer.score(index, query, term, *info, &documents, &mut scores);
        }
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
    ) -> Vec<Candidate<'a>> {
        match self {
            Self::Code => {
                let mut scores = crate::code::candidates(index, query);
                if let Some(config) = crate::code::phrase_config(query) {
                    let prepared = crate::proximity::prepare(index, query, &config);
                    let mut scratch = crate::proximity::Scratch::default();
                    for row in &mut scores {
                        row.score += prepared
                            .bonus(row.metadata.id, &config, &mut scratch)
                            .min(4.0);
                    }
                }
                scores
            }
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
                let mut scores = score_with(
                    BM25 {
                        hyper_params: params.clone(),
                    },
                    index,
                    query,
                );
                if scores.is_empty() {
                    return scores;
                }
                let prepared = crate::proximity::prepare(index, query, config);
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
        }
    }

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
        let mut candidates = self.candidates(index, query);
        #[cfg(feature = "tracing")]
        tracing::info!(
            candidates = candidates.len(),
            returned = top_n.min(candidates.len()),
            "ranked files"
        );
        if candidates.is_empty() {
            return None;
        }
        for candidate in &mut candidates {
            candidate.score += candidate.metadata.quality_signals.prior_score();
        }
        if top_n < candidates.len() {
            candidates.select_nth_unstable_by(top_n, Candidate::compare);
            candidates.truncate(top_n);
        }
        candidates.sort_unstable_by(Candidate::compare);
        Some(Scored(
            candidates.into_iter().map(Candidate::into_score).collect(),
        ))
    }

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
            RankingAlgo::CosineSimilarity
            | RankingAlgo::QueryLikelihood(_)
            | RankingAlgo::TFIDF => explain_matched_terms(index, query, doc_id),
        };

        let positional_bonus = match self {
            Self::Code => crate::code::phrase_config(query).map_or(0.0, |config| {
                crate::proximity::positional_bonus(index, query, doc_id, &config).min(4.0)
            }),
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

    pub fn needs_fielded_index(&self) -> bool {
        matches!(
            self,
            Self::Code | Self::BM25F(_) | Self::BM25Proximity(_, _)
        )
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
                term_doc.term_freq as f64,
                term_doc.length as f64,
                avgdl,
            );

            Some(TermExplanation {
                term: term.0.clone(),
                provenance: query_term.provenance.as_str().to_string(),
                query_weight: query_term.weight,
                term_frequency: term_doc.term_freq,
                document_frequency: documents.len(),
                idf: term_idf,
                matched_fields: field_contributions(term_doc, contribution),
                contribution,
            })
        })
        .collect()
}

fn explain_matched_terms<I>(index: &I, query: &AnalyzedQuery, doc_id: DocId) -> Vec<TermExplanation>
where
    I: RankedIndexReader + Sync,
{
    query
        .terms()
        .filter_map(|(term, query_term)| {
            let documents = index.postings(term)?;
            let term_doc = documents.get(doc_id)?;
            Some(TermExplanation {
                term: term.0.clone(),
                provenance: query_term.provenance.as_str().to_string(),
                query_weight: query_term.weight,
                term_frequency: term_doc.term_freq,
                document_frequency: documents.len(),
                idf: idf(index.num_docs(), documents.len()),
                matched_fields: field_contributions(term_doc, 0.0),
                contribution: 0.0,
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
                term_frequency: term_doc.term_freq,
                document_frequency: documents.len(),
                idf: term_idf,
                matched_fields: field_contributions_with_weights(
                    term_doc,
                    contribution,
                    hyper_params,
                    query.intent(),
                ),
                contribution,
            })
        })
        .collect()
}

fn field_contributions(term_doc: &TermDocument, contribution: f64) -> Vec<FieldContribution> {
    let mut fields = DocumentField::ALL
        .into_iter()
        .filter_map(|field| {
            let term_frequency = term_doc.field_term_freq(field);
            if term_frequency == 0 {
                return None;
            }

            let proportional_contribution = if term_doc.term_freq == 0 {
                0.0
            } else {
                contribution * term_frequency as f64 / term_doc.term_freq as f64
            };

            Some(FieldContribution {
                field,
                term_frequency,
                field_length: term_doc.field_length(field),
                field_weight: 1.0,
                contribution: proportional_contribution,
            })
        })
        .collect::<Vec<_>>();

    fields.sort_by_key(|field| field.field);
    fields
}

fn field_contributions_with_weights(
    term_doc: &TermDocument,
    contribution: f64,
    hyper_params: &BM25FHyperParams,
    intent: repo_reaper_query::QueryIntent,
) -> Vec<FieldContribution> {
    let mut fields = DocumentField::ALL
        .into_iter()
        .filter_map(|field| {
            let term_frequency = term_doc.field_term_freq(field);
            if term_frequency == 0 {
                return None;
            }

            let proportional_contribution = if term_doc.term_freq == 0 {
                0.0
            } else {
                contribution * term_frequency as f64 / term_doc.term_freq as f64
            };

            Some(FieldContribution {
                field,
                term_frequency,
                field_length: term_doc.field_length(field),
                field_weight: hyper_params.intent_field_weight(field, intent),
                contribution: proportional_contribution,
            })
        })
        .collect::<Vec<_>>();

    fields.sort_by_key(|field| field.field);
    fields
}

fn static_quality_explanation<I>(index: &I, doc_id: DocId) -> Vec<StaticQualityContribution>
where
    I: RankedIndexReader + Sync,
{
    let Some(metadata) = index.document(doc_id) else {
        return Vec::new();
    };
    let signals = &metadata.quality_signals;

    let mut contributions = Vec::new();
    push_quality(&mut contributions, "generated", signals.generated, -0.55);
    push_quality(&mut contributions, "vendor", signals.vendor, -0.45);
    push_quality(&mut contributions, "test", signals.test, -0.08);
    push_quality(&mut contributions, "entry_point", signals.entry_point, 0.28);
    push_quality(&mut contributions, "readme", signals.readme, 0.22);
    push_quality(
        &mut contributions,
        "config_or_manifest",
        signals.config_or_manifest,
        0.20,
    );
    push_quality(
        &mut contributions,
        "public_entry_point",
        signals.public_entry_point,
        0.12,
    );

    let depth_contribution = match signals.file_depth {
        0 | 1 => 0.10,
        2 => 0.04,
        3..=5 => 0.0,
        _ => -0.08,
    };
    contributions.push(StaticQualityContribution {
        signal: "file_depth".to_string(),
        value: signals.file_depth as f64,
        contribution: depth_contribution,
    });

    let size_contribution = if signals.file_size_bytes > 750_000 {
        -0.18
    } else if signals.file_size_bytes > 250_000 {
        -0.08
    } else {
        0.0
    };
    contributions.push(StaticQualityContribution {
        signal: "file_size_bytes".to_string(),
        value: signals.file_size_bytes as f64,
        contribution: size_contribution,
    });

    contributions.push(StaticQualityContribution {
        signal: "reference_count".to_string(),
        value: signals.reference_count as f64,
        contribution: signals.reference_count.min(12) as f64 * 0.015,
    });

    contributions
}

fn push_quality(
    contributions: &mut Vec<StaticQualityContribution>,
    signal: &str,
    value: bool,
    contribution: f64,
) {
    contributions.push(StaticQualityContribution {
        signal: signal.to_string(),
        value: if value { 1.0 } else { 0.0 },
        contribution: if value { contribution } else { 0.0 },
    });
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
    };

    use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
    use repo_reaper_documents::DocumentMetadata;
    use repo_reaper_index::{
        InvertedIndex, OwnedPostingList, PostingList, RankedIndexReader, TermDocument,
    };
    use repo_reaper_query::AnalyzedQuery;
    use repo_reaper_tokenizer::Config;
    use repo_reaper_types::{DocId, DocumentField, FileType, Term};
    use rust_stemmers::{Algorithm, Stemmer};

    use super::{BM25FHyperParams, BM25HyperParams, ProximityConfig, RankingAlgo};

    quickcheck::quickcheck! {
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
        assert_eq!(phrase.results[0].explanation.positional_bonus, 2.0);
        assert_eq!(phrase.results[1].explanation.positional_bonus, 0.0);
        let tests = search("tests store");
        assert_eq!(
            tests.results[0].score.doc_path,
            Path::new("tests/sample.dsl")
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
        postings: HashMap<Term, OwnedPostingList>,
        documents: HashMap<DocId, DocumentMetadata>,
    }

    impl RankedIndexReader for OwnedPostingsReader {
        type Postings<'a> = OwnedPostingList;

        fn postings(&self, term: &Term) -> Option<Self::Postings<'_>> {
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
                    .map(|(_, term_doc)| term_doc.term_freq)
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
    fn ranking_uses_reader_trait_with_owned_posting_lists() {
        let rust = Term("rust".to_string());
        let first = DocId::from_u32(0);
        let second = DocId::from_u32(1);
        let reader = OwnedPostingsReader {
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
                        field_lengths: HashMap::new(),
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
                        field_lengths: HashMap::new(),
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
