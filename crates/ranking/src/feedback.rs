//! Pseudo-relevance feedback: widen a query with terms from its own top results.
//!
//! New terms come from high-signal fields such as file names, paths and symbols, never from body text or
//! comments. The index must therefore store fields.
//! [`RankingAlgo::rank_with_feedback`](crate::RankingAlgo::rank_with_feedback) runs the whole loop.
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
//! use repo_reaper_ranking::{RankingAlgo, feedback::expand_query_with_feedback};
//!
//! let index = build_index(&[("auth_session.txt", "unrelated")], IndexMode::Lexical);
//! let query = AnalyzedQuery::new_code_search("auth", &config);
//! let seeds = RankingAlgo::Code.rank(&index, &query, 5).unwrap().0;
//!
//! let expanded = expand_query_with_feedback(&index, &query, &seeds, 5);
//! assert!(!query.terms().any(|(term, _)| term.0 == "session"));
//! assert!(expanded.terms().any(|(term, _)| term.0 == "session"));
//! ```

use std::collections::{HashMap, HashSet};

use repo_reaper_postings::{PostingList, TermDocument};
use repo_reaper_query::AnalyzedQuery;
pub use repo_reaper_reader::FeedbackTermSource;
use repo_reaper_types::{DocId, DocumentField, Term};

use crate::Score;

/// A candidate expansion term, with the evidence for it.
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
/// use repo_reaper_ranking::{Score, feedback::collect_feedback_terms};
/// use repo_reaper_types::DocumentField;
///
/// let index = build_index(&[("auth_session.txt", "session")], IndexMode::Lexical);
/// let query = AnalyzedQuery::new_code_search("auth", &config);
/// let seed = Score { doc_path: "auth_session.txt".into(), score: 1.0 };
///
/// let terms = collect_feedback_terms(&index, &query, &[seed], 10);
/// let session = terms.iter().find(|found| found.term.0 == "session").unwrap();
/// assert_eq!(session.source_documents, [index.doc_id(Path::new("auth_session.txt")).unwrap()]);
/// assert!(session.source_fields.contains(&DocumentField::FileName));
/// assert!(!session.source_fields.contains(&DocumentField::Content)); // body text never counts
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct FeedbackTerm {
    /// Term as indexed. Never one of the original query terms.
    pub term: Term,
    /// Query weight to give the term: above 0.0 and at most 0.45. An original query term weighs 1.0 per use.
    pub weight: f64,
    /// Seed documents that contain the term in a high-signal field, in ascending ID order.
    pub source_documents: Vec<DocId>,
    /// High-signal fields in which the term was found, in [`DocumentField`] order without duplicates.
    pub source_fields: Vec<DocumentField>,
}

/// Returns a copy of `query` with up to `max_terms` weighted terms added from `seed_results`.
///
/// Original terms and phrases keep their weights. Added terms are the strongest from
/// [`collect_feedback_terms`] and are marked
/// [`QueryTermProvenance::Feedback`](repo_reaper_query::QueryTermProvenance::Feedback).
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
/// use repo_reaper_query::QueryTermProvenance;
/// use repo_reaper_ranking::{Score, feedback::expand_query_with_feedback};
///
/// let index = build_index(&[("auth_session.txt", "unrelated")], IndexMode::Lexical);
/// let query = AnalyzedQuery::new_code_search("auth", &config);
/// let seed = Score { doc_path: "auth_session.txt".into(), score: 1.0 };
///
/// let expanded = expand_query_with_feedback(&index, &query, &[seed], 10);
/// let provenance = |name: &str| {
///     expanded.terms().find(|(term, _)| term.0 == name).unwrap().1.provenance
/// };
/// assert_eq!(provenance("auth"), QueryTermProvenance::Original);
/// assert_eq!(provenance("session"), QueryTermProvenance::Feedback);
/// ```
pub fn expand_query_with_feedback<I>(
    index: &I,
    query: &AnalyzedQuery,
    seed_results: &[Score],
    max_terms: usize,
) -> AnalyzedQuery
where
    I: FeedbackTermSource + Sync,
{
    let mut feedback_terms = collect_feedback_terms(index, query, seed_results, max_terms);
    feedback_terms.sort_by(|left, right| {
        right
            .weight
            .total_cmp(&left.weight)
            .then_with(|| left.term.0.cmp(&right.term.0))
    });
    feedback_terms.truncate(max_terms);

    let mut expanded = query.clone();
    expanded.add_feedback_terms(
        feedback_terms
            .into_iter()
            .map(|term| (term.term, term.weight))
            .collect(),
    );
    expanded
}

/// Returns the strongest terms found in the seed documents but not in the query, heaviest first.
///
/// At most `max_terms` are returned, with ties in ascending term order. Terms score only for matches in
/// file names, paths, identifiers, symbols, imports and string literals. A weight is the average over all
/// indexed seeds, capped at 0.45. Seeds whose path is not in the index are ignored. The search scans the
/// index's whole vocabulary.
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
/// use repo_reaper_ranking::{Score, feedback::collect_feedback_terms};
///
/// let index = build_index(
///     &[("auth_session.txt", "ordinary words"), ("other.txt", "")],
///     IndexMode::Lexical,
/// );
/// let query = AnalyzedQuery::new_code_search("auth", &config);
/// let seed = Score { doc_path: "auth_session.txt".into(), score: 1.0 };
///
/// let terms = collect_feedback_terms(&index, &query, &[seed], 10);
/// assert!(terms.iter().any(|found| found.term.0 == "session"));
/// assert!(terms.iter().all(|found| found.term.0 != "auth")); // already in the query
/// assert!(terms.iter().all(|found| found.term.0 != "other")); // not in a seed
/// ```
pub fn collect_feedback_terms<I>(
    index: &I,
    query: &AnalyzedQuery,
    seed_results: &[Score],
    max_terms: usize,
) -> Vec<FeedbackTerm>
where
    I: FeedbackTermSource + Sync,
{
    let original_terms = query
        .terms()
        .map(|(term, _)| term.0.clone())
        .collect::<HashSet<_>>();
    let seed_doc_ids = seed_results
        .iter()
        .filter_map(|score| index.doc_id(&score.doc_path))
        .collect::<Vec<_>>();
    let mut candidates: HashMap<Term, FeedbackAccumulator> = HashMap::new();

    for term in index.feedback_terms() {
        if original_terms.contains(&term.0) {
            continue;
        }
        let Some(documents) = index.postings(term) else {
            continue;
        };

        for doc_id in &seed_doc_ids {
            let Some(term_doc) = documents.get(*doc_id) else {
                continue;
            };
            let field_weight = high_signal_field_weight(term_doc);
            if field_weight == 0.0 {
                continue;
            }

            let accumulator = candidates.entry(term.clone()).or_default();
            accumulator.weight += field_weight * term_doc.term_freq() as f64;
            accumulator.source_documents.insert(*doc_id);
            for field in DocumentField::ALL {
                if term_doc.field_term_freq(field) > 0 && high_signal_field(field) > 0.0 {
                    accumulator.source_fields.insert(field);
                }
            }
        }
    }

    let mut terms = candidates
        .into_iter()
        .map(|(term, accumulator)| {
            let mut source_documents = accumulator.source_documents.into_iter().collect::<Vec<_>>();
            source_documents.sort_by_key(|doc_id| doc_id.as_u32());
            let mut source_fields = accumulator.source_fields.into_iter().collect::<Vec<_>>();
            source_fields.sort_unstable();

            FeedbackTerm {
                term,
                weight: (accumulator.weight / seed_doc_ids.len().max(1) as f64).min(0.45),
                source_documents,
                source_fields,
            }
        })
        .collect::<Vec<_>>();

    terms.sort_by(|left, right| {
        right
            .weight
            .total_cmp(&left.weight)
            .then_with(|| left.term.0.cmp(&right.term.0))
    });
    terms.truncate(max_terms);
    terms
}

#[derive(Default)]
struct FeedbackAccumulator {
    weight: f64,
    source_documents: HashSet<DocId>,
    source_fields: HashSet<DocumentField>,
}

fn high_signal_field_weight(term_doc: &TermDocument) -> f64 {
    DocumentField::ALL
        .into_iter()
        .map(|field| high_signal_field(field) * term_doc.field_term_freq(field) as f64)
        .sum()
}

fn high_signal_field(field: DocumentField) -> f64 {
    match field {
        DocumentField::FileName => 0.28,
        DocumentField::RelativePath => 0.20,
        DocumentField::Identifier => 0.22,
        DocumentField::Symbol => 0.24,
        DocumentField::Import => 0.14,
        DocumentField::StringLiteral => 0.12,
        DocumentField::Extension
        | DocumentField::Content
        | DocumentField::Comment
        | DocumentField::Frontmatter => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashSet,
        path::{Path, PathBuf},
    };

    use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
    use repo_reaper_index::InvertedIndex;
    use repo_reaper_query::{AnalyzedQuery, QueryTermProvenance};
    use repo_reaper_tokenizer::Config;
    use rust_stemmers::{Algorithm, Stemmer};

    use super::{collect_feedback_terms, expand_query_with_feedback};
    use crate::Score;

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
    fn feedback_terms_use_high_signal_fields() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(dir.path(), "src/auth_repository.rs", "fn unrelated() {}");
        let index = InvertedIndex::new_fielded(dir.path(), &test_config(), Some(dir.path()));
        let seed_results = vec![Score {
            doc_path: PathBuf::from("src/auth_repository.rs"),
            score: 1.0,
        }];
        let query = AnalyzedQuery::new_code_search("auth", &test_config());

        let terms = collect_feedback_terms(&index, &query, &seed_results, 4);

        assert!(terms.iter().any(|term| term.term.0 == "repository"));
    }

    #[test]
    fn expanded_query_marks_feedback_provenance() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(dir.path(), "src/auth_repository.rs", "fn unrelated() {}");
        let index = InvertedIndex::new_fielded(dir.path(), &test_config(), Some(dir.path()));
        let seed_results = vec![Score {
            doc_path: PathBuf::from("src/auth_repository.rs"),
            score: 1.0,
        }];
        let query = AnalyzedQuery::new_code_search("auth", &test_config());

        let expanded = expand_query_with_feedback(&index, &query, &seed_results, 4);

        assert!(
            expanded
                .terms()
                .any(|(term, query_term)| term.0 == "repository"
                    && query_term.provenance == QueryTermProvenance::Feedback)
        );
    }
}
