//! BM25F: BM25 over a term frequency that weights each document field.
//!
//! A match in a file name can count for more than one in the body. The weights also shift with the
//! query's intent.
//!
//! ```
//! use repo_reaper_query::QueryIntent;
//! use repo_reaper_ranking::bm25f::BM25FHyperParams;
//! use repo_reaper_types::DocumentField;
//!
//! let params = BM25FHyperParams::code_search_defaults();
//! let weight = |field| params.intent_field_weight(field, QueryIntent::Path);
//! assert!(weight(DocumentField::FileName) > weight(DocumentField::Content));
//! ```

use std::collections::HashMap;

use repo_reaper_postings::{PostingList, TermDocument};
use repo_reaper_query::{AnalyzedQuery, QueryIntent, QueryTerm};
use repo_reaper_reader::{RankedIndexReader, idf};
use repo_reaper_types::{DocumentField, Term};

use crate::{ScoreAccumulator, scorer::Scorer};

/// Tuning constants and per-field weights for BM25F.
///
/// ```
/// use std::collections::HashMap;
///
/// use repo_reaper_ranking::BM25FHyperParams;
/// use repo_reaper_types::DocumentField;
///
/// let params = BM25FHyperParams {
///     field_weights: HashMap::from([(DocumentField::Symbol, 6.0)]),
///     ..BM25FHyperParams::code_search_defaults()
/// };
/// assert_eq!(params.field_weight(DocumentField::Symbol), 6.0);
/// ```
#[derive(serde::Deserialize, Debug, Clone)]
pub struct BM25FHyperParams {
    /// How slowly the weighted term frequency saturates. A term's score approaches `k1 + 1` times its weight.
    pub k1: f64,
    /// Strength of length normalization within each field, from 0.0 (none) to 1.0 (fully proportional).
    pub b: f64,
    /// Multiplier for matches in each field, before the intent adjustment. A missing field weighs 1.0.
    pub field_weights: HashMap<DocumentField, f64>,
}

impl BM25FHyperParams {
    /// Returns weights that favor file names, then paths and symbols, then identifiers over body text.
    ///
    /// ```
    /// use repo_reaper_ranking::BM25FHyperParams;
    /// use repo_reaper_types::DocumentField;
    ///
    /// let params = BM25FHyperParams::code_search_defaults();
    /// assert_eq!((params.k1, params.b), (1.2, 0.75));
    /// assert_eq!(params.field_weight(DocumentField::FileName), 8.0);
    /// assert_eq!(params.field_weight(DocumentField::Content), 1.0);
    /// ```
    pub fn code_search_defaults() -> Self {
        Self {
            k1: 1.2,
            b: 0.75,
            field_weights: HashMap::from([
                (DocumentField::FileName, 8.0),
                (DocumentField::RelativePath, 4.0),
                (DocumentField::Extension, 0.25),
                (DocumentField::Content, 1.0),
                (DocumentField::Identifier, 3.0),
                (DocumentField::Symbol, 4.0),
                (DocumentField::Import, 2.0),
                (DocumentField::Comment, 0.8),
                (DocumentField::StringLiteral, 0.8),
                (DocumentField::Frontmatter, 1.2),
            ]),
        }
    }

    /// Returns the configured weight of `field`, or 1.0 if none is set.
    ///
    /// ```
    /// use std::collections::HashMap;
    ///
    /// use repo_reaper_ranking::BM25FHyperParams;
    /// use repo_reaper_types::DocumentField;
    ///
    /// let params = BM25FHyperParams {
    ///     k1: 1.2,
    ///     b: 0.75,
    ///     field_weights: HashMap::from([(DocumentField::Comment, 0.5)]),
    /// };
    /// assert_eq!(params.field_weight(DocumentField::Comment), 0.5);
    /// assert_eq!(params.field_weight(DocumentField::Content), 1.0);
    /// ```
    pub fn field_weight(&self, field: DocumentField) -> f64 {
        self.field_weights.get(&field).copied().unwrap_or(1.0)
    }

    /// Returns the weight of `field` multiplied by a fixed adjustment for the query's intent.
    ///
    /// For example, a path query favors file names, and an error message favors string literals.
    ///
    /// ```
    /// use repo_reaper_query::QueryIntent;
    /// use repo_reaper_ranking::BM25FHyperParams;
    /// use repo_reaper_types::DocumentField;
    ///
    /// let params = BM25FHyperParams::code_search_defaults();
    /// let weight = params.intent_field_weight(DocumentField::FileName, QueryIntent::Path);
    /// assert_eq!(weight, 12.0); // 8.0 configured * 1.5 for path queries
    /// ```
    pub fn intent_field_weight(&self, field: DocumentField, intent: QueryIntent) -> f64 {
        let base = self.field_weight(field);
        let multiplier = match intent {
            QueryIntent::Path => match field {
                DocumentField::FileName => 1.5,
                DocumentField::RelativePath => 2.2,
                DocumentField::Extension => 1.4,
                DocumentField::Content => 0.45,
                DocumentField::Identifier
                | DocumentField::Symbol
                | DocumentField::Import
                | DocumentField::Frontmatter
                | DocumentField::Comment
                | DocumentField::StringLiteral => 0.6,
            },
            QueryIntent::Identifier => match field {
                DocumentField::FileName => 1.15,
                DocumentField::RelativePath => 1.1,
                DocumentField::Identifier => 1.7,
                DocumentField::Symbol => 1.8,
                DocumentField::Import => 1.1,
                DocumentField::Content => 0.75,
                DocumentField::Extension
                | DocumentField::Comment
                | DocumentField::StringLiteral
                | DocumentField::Frontmatter => 0.8,
            },
            QueryIntent::ErrorMessage => match field {
                DocumentField::StringLiteral => 2.0,
                DocumentField::Content => 1.25,
                DocumentField::Symbol => 1.1,
                DocumentField::Comment => 0.9,
                DocumentField::FileName
                | DocumentField::RelativePath
                | DocumentField::Extension
                | DocumentField::Identifier
                | DocumentField::Import
                | DocumentField::Frontmatter => 0.7,
            },
            QueryIntent::Config => match field {
                DocumentField::FileName => 1.5,
                DocumentField::RelativePath => 1.8,
                DocumentField::Extension => 1.7,
                DocumentField::Identifier => 1.25,
                DocumentField::Frontmatter => 1.8,
                DocumentField::Content => 0.9,
                DocumentField::Symbol | DocumentField::Import => 1.0,
                DocumentField::Comment | DocumentField::StringLiteral => 0.8,
            },
            QueryIntent::NaturalLanguage => match field {
                DocumentField::Content => 1.1,
                DocumentField::Comment => 1.35,
                DocumentField::Frontmatter => 1.2,
                DocumentField::Identifier | DocumentField::Symbol | DocumentField::Import => 0.9,
                DocumentField::FileName
                | DocumentField::RelativePath
                | DocumentField::Extension
                | DocumentField::StringLiteral => 0.8,
            },
        };

        base * multiplier
    }
}

/// Scores each term by its field-weighted frequency and its rarity.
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
///
/// // Both files mention the term once, but one of them is named after it.
/// let index = build_index(
///     &[("lock.txt", "acquire"), ("other.txt", "lock")],
///     IndexMode::Ranked,
/// );
/// let algo = RankingAlgo::BM25F(BM25FHyperParams::code_search_defaults());
/// let query = AnalyzedQuery::new_code_search("lock", &config);
/// let hits = algo.rank(&index, &query, 10).unwrap().0;
/// assert_eq!(hits[0].doc_path, Path::new("lock.txt"));
/// ```
pub struct BM25F {
    /// Constants and field weights used for every term.
    pub hyper_params: BM25FHyperParams,
}

impl BM25F {
    /// Returns the term's frequency in one document, summed over fields with weights and length normalization.
    ///
    /// A field of average length contributes its frequency times [`BM25FHyperParams::intent_field_weight`].
    /// Longer fields contribute less. An unfielded posting returns its plain term frequency.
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
    /// use repo_reaper_query::QueryIntent;
    /// use repo_reaper_ranking::{BM25F, BM25FHyperParams};
    /// use repo_reaper_types::Term;
    ///
    /// // With one file, every field has average length.
    /// let index = build_index(&[("a.txt", "lock lock lock")], IndexMode::Lexical);
    /// let (_, posting) = index.get_postings(&Term("lock".into())).unwrap().iter().next().unwrap();
    /// let bm25f = BM25F { hyper_params: BM25FHyperParams::code_search_defaults() };
    ///
    /// let tf = bm25f.weighted_term_frequency(&index, posting, QueryIntent::NaturalLanguage);
    /// assert!((tf - 3.0 * 1.1).abs() < 1e-12); // three body matches at 1.0 * 1.1
    /// ```
    pub fn weighted_term_frequency<I>(
        &self,
        index: &I,
        term_doc: &TermDocument,
        intent: QueryIntent,
    ) -> f64
    where
        I: RankedIndexReader,
    {
        if !term_doc.is_fielded() {
            return term_doc.term_freq() as f64;
        }

        term_doc
            .matched_fields()
            .map(|(field, frequency, length)| {
                self.field_tf(index, field, frequency, length, intent)
            })
            .sum()
    }

    #[inline]
    pub(crate) fn field_tf(
        &self,
        index: &impl RankedIndexReader,
        field: DocumentField,
        frequency: usize,
        length: usize,
        intent: QueryIntent,
    ) -> f64 {
        let avg = index.avg_field_length(field);
        if avg == 0.0 {
            return 0.0;
        }
        let tf = frequency as f64
            / (1.0 - self.hyper_params.b + self.hyper_params.b * length as f64 / avg);
        self.hyper_params.intent_field_weight(field, intent) * tf
    }

    /// Returns a term's score contribution from its [weighted frequency](Self::weighted_term_frequency).
    ///
    /// Only `k1` applies here, since the weighted frequency already accounts for length. Returns 0.0 if
    /// `weighted_tf` is zero.
    ///
    /// ```
    /// use repo_reaper_ranking::{BM25F, BM25FHyperParams};
    ///
    /// let bm25f = BM25F { hyper_params: BM25FHyperParams::code_search_defaults() };
    /// assert_eq!(bm25f.score_weighted_tf(1.0, 2.0, 1.0), 2.0); // weight * idf
    /// assert_eq!(bm25f.score_weighted_tf(1.0, 2.0, 0.0), 0.0);
    ///
    /// // However strong the match, the score stays below weight * idf * (k1 + 1).
    /// assert!(bm25f.score_weighted_tf(1.0, 2.0, 1e6) < 4.4);
    /// ```
    pub fn score_weighted_tf(&self, query_weight: f64, idf: f64, weighted_tf: f64) -> f64 {
        if weighted_tf == 0.0 {
            return 0.0;
        }

        query_weight * idf * (weighted_tf * (self.hyper_params.k1 + 1.0))
            / (weighted_tf + self.hyper_params.k1)
    }
}

impl Scorer for BM25F {
    fn score<I, P>(
        &self,
        index: &I,
        query: &AnalyzedQuery,
        _: &Term,
        query_term: QueryTerm,
        documents: &P,
        scores: &mut ScoreAccumulator,
    ) where
        I: RankedIndexReader + Sync,
        P: PostingList + Sync,
    {
        let num_docs = index.num_docs();
        let idf = idf(num_docs, documents.len());

        documents.iter().for_each(|(doc_id, term_doc)| {
            let weighted_tf = self.weighted_term_frequency(index, term_doc, query.intent());
            let score = self.score_weighted_tf(query_term.weight, idf, weighted_tf);

            scores.add(doc_id, score);
        });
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
    use repo_reaper_query::{AnalyzedQuery, QueryIntent};
    use repo_reaper_tokenizer::Config;
    use rust_stemmers::{Algorithm, Stemmer};

    use super::{BM25F, BM25FHyperParams};
    use crate::{BM25HyperParams, RankingAlgo};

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

    fn bm25f() -> RankingAlgo {
        RankingAlgo::BM25F(BM25FHyperParams::code_search_defaults())
    }

    #[test]
    fn filename_match_can_outrank_generic_content_match() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(dir.path(), "src/inverted_index.rs", "fn unrelated() {}");
        write_temp_file(
            dir.path(),
            "src/generic.rs",
            "inverted index inverted index inverted index",
        );

        let index = InvertedIndex::new_fielded(dir.path(), &test_config(), Some(dir.path()));
        let query = AnalyzedQuery::new_code_search("inverted index", &test_config());

        let ranked = bm25f().rank(&index, &query, 2).unwrap().0;

        assert_eq!(ranked[0].doc_path, PathBuf::from("src/inverted_index.rs"));
    }

    #[test]
    fn bm25f_keeps_plain_bm25_available_for_comparison() {
        let index =
            InvertedIndex::from_documents(&[("a.rs", &[("rust", 3)]), ("b.rs", &[("rust", 1)])]);
        let query = AnalyzedQuery::new("rust", &test_config());

        let bm25 = RankingAlgo::BM25(BM25HyperParams { k1: 1.2, b: 0.75 })
            .rank(&index, &query, 2)
            .unwrap();
        let bm25f = bm25f().rank(&index, &query, 2).unwrap();

        assert_eq!(bm25.0[0].doc_path, bm25f.0[0].doc_path);
    }

    #[test]
    fn weighted_term_frequency_uses_field_weights() {
        let dir = tempfile::tempdir().unwrap();
        write_temp_file(dir.path(), "src/query_id.rs", "fn unrelated() {}");

        let index = InvertedIndex::new_fielded(dir.path(), &test_config(), Some(dir.path()));
        let doc_id = index.doc_id(Path::new("src/query_id.rs")).unwrap();
        let term_doc = index
            .get_postings(&repo_reaper_types::Term("query_id".to_string()))
            .unwrap()
            .get(&doc_id)
            .unwrap();
        let weighted_tf = BM25F {
            hyper_params: BM25FHyperParams::code_search_defaults(),
        }
        .weighted_term_frequency(&index, term_doc, QueryIntent::Identifier);

        assert!(weighted_tf > term_doc.term_freq() as f64);
    }
}
