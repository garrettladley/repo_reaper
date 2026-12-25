//! Query analysis and expansion.
//!
//! [`AnalyzedQuery`] turns request text into weighted terms, quoted phrases, a
//! [`QueryIntent`] and [`CodeHints`]. Rankers read those instead of the raw text.
//! [`suggest_literals`] picks fixed strings to search for from a longer issue.
//!
//! ```
//! use repo_reaper_query::{AnalyzedQuery, QueryIntent};
//! use repo_reaper_tokenizer::Config;
//!
//! let config = Config::default();
//! let query = AnalyzedQuery::new_code_search("readPacket", &config);
//!
//! assert_eq!(query.intent(), QueryIntent::Identifier);
//! assert_eq!(query.to_string(), "packet read readpacket");
//! ```

mod hints;
mod probes;

use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, OnceLock},
};

pub use hints::{CodeHints, Mention, has_file_suffix};
pub use probes::suggest_literals;
use repo_reaper_tokenizer::{AnalyzerProfile, Config, n_gram_transform};
use repo_reaper_types::{AnalyzerField, FileType, Term};

/// A query split into weighted terms, with its phrases, intent and original text.
///
/// Terms are distinct and kept in lexicographic order. [`Display`](std::fmt::Display)
/// writes them in that order, separated by spaces.
///
/// ```
/// use std::collections::HashMap;
/// use repo_reaper_query::AnalyzedQuery;
/// use repo_reaper_types::Term;
///
/// let query = AnalyzedQuery::from_frequencies(
///     "scan packet scan",
///     HashMap::from([(Term("scan".into()), 2), (Term("packet".into()), 1)]),
/// );
/// assert_eq!(query.original_text(), "scan packet scan");
/// assert_eq!(query.to_string(), "packet scan");
/// ```
#[derive(Clone, Debug)]
pub struct AnalyzedQuery {
    analysis: Arc<QueryAnalysis>,
    implicit_proximity: bool,
    // Only added or reweighted terms are local to a feedback query.
    feedback: BTreeMap<Term, QueryTerm>,
    len: usize,
}

// Feedback changes weights, never the evidence from the original request.
#[derive(Debug)]
struct QueryAnalysis {
    original_text: String,
    hints: OnceLock<CodeHints>,
    intent: QueryIntent,
    phrases: Vec<QueryPhrase>,
    terms: Vec<(Term, QueryTerm)>,
}

/// How often a term was asked for, how much it counts, and where it came from.
///
/// ```
/// use std::collections::HashMap;
/// use repo_reaper_query::{AnalyzedQuery, QueryTerm, QueryTermProvenance};
/// use repo_reaper_types::Term;
///
/// let query =
///     AnalyzedQuery::from_frequencies("scan scan", HashMap::from([(Term("scan".into()), 2)]));
/// let (_, term) = query.terms().next().unwrap();
/// assert_eq!(
///     *term,
///     QueryTerm { frequency: 2, weight: 2.0, provenance: QueryTermProvenance::Original }
/// );
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QueryTerm {
    /// Occurrences in the query. Terms added by weight alone have a frequency of 1.
    pub frequency: u32,
    /// Contribution to the score. Starts equal to `frequency` for terms built from
    /// counts, and grows when expansion or feedback adds the same term again.
    pub weight: f64,
    /// What first introduced the term. Later additions do not change it.
    pub provenance: QueryTermProvenance,
}

/// The kind of thing a query appears to look for, as guessed by [`classify_query_intent`].
///
/// Serializes as a snake case string.
///
/// ```
/// use repo_reaper_query::{QueryIntent, classify_query_intent};
///
/// assert_eq!(classify_query_intent("src/lexer.rs"), QueryIntent::Path);
/// assert_eq!(classify_query_intent("read_packet"), QueryIntent::Identifier);
/// assert_eq!(classify_query_intent("where are packets read"), QueryIntent::NaturalLanguage);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryIntent {
    /// A file name or a path.
    Path,
    /// A single code-like name.
    Identifier,
    /// Anything that matches no other kind, including plain lowercase words.
    NaturalLanguage,
    /// An error report, or any text holding a double quote.
    ErrorMessage,
    /// A question about configuration, or a `key=value` style setting.
    Config,
}

/// What put a term into a query.
///
/// ```
/// use std::collections::HashMap;
/// use repo_reaper_query::{AnalyzedQuery, QueryTermProvenance};
/// use repo_reaper_types::Term;
///
/// let mut query =
///     AnalyzedQuery::from_frequencies("scan", HashMap::from([(Term("scan".into()), 1)]));
/// query.add_feedback_terms(HashMap::from([(Term("token".into()), 0.5)]));
///
/// let sources: Vec<_> = query.terms().map(|(_, term)| term.provenance).collect();
/// assert_eq!(sources, [QueryTermProvenance::Original, QueryTermProvenance::Feedback]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueryTermProvenance {
    /// Supplied when the query was built.
    Original,
    /// Added from the built-in list of abbreviations.
    ControlledExpansion,
    /// Added by [`AnalyzedQuery::add_feedback_terms`].
    Feedback,
}

/// Which sources may add terms to a query. Everything is off by default.
///
/// ```
/// use repo_reaper_query::{AnalyzedQuery, QueryExpansionConfig};
/// use repo_reaper_tokenizer::Config;
///
/// let config = Config::default();
/// let expansion = QueryExpansionConfig { controlled: true, ..Default::default() };
/// let query = AnalyzedQuery::new_code_search_with_expansion("open db", &config, expansion);
/// assert_eq!(query.to_string(), "database db open");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct QueryExpansionConfig {
    /// Expand known abbreviations, such as `db` to `database`, when
    /// [`QueryIntent::allows_controlled_expansion`] is true.
    pub controlled: bool,
    /// Record that the caller wants relevance feedback. Building a query ignores
    /// this. The caller adds terms with [`AnalyzedQuery::add_feedback_terms`].
    pub feedback: bool,
}

/// A double-quoted part of a query that holds at least two terms.
///
/// ```
/// use repo_reaper_query::AnalyzedQuery;
/// use repo_reaper_types::Term;
/// use repo_reaper_tokenizer::Config;
///
/// let config = Config::default();
/// let query = AnalyzedQuery::new_code_search(r#""Ranked search" bm25"#, &config);
/// let phrase = &query.phrases()[0];
/// assert_eq!(phrase.raw, "Ranked search");
/// assert_eq!(phrase.terms, [Term("ranked".into()), Term("search".into())]);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueryPhrase {
    /// Text between the quotes, unchanged.
    pub raw: String,
    /// Analyzed terms of `raw` in text order. Repeats are kept.
    pub terms: Vec<Term>,
}

impl AnalyzedQuery {
    /// Analyzes `query` as prose, dropping stop words and stemming what remains.
    ///
    /// Terms are n-grams of `config.n_grams` tokens joined by spaces. Phrases always
    /// hold single tokens. Use [`new_code_search`](Self::new_code_search) to match
    /// source code.
    ///
    /// ```
    /// use repo_reaper_query::AnalyzedQuery;
    /// use repo_reaper_tokenizer::Config;
    ///
    /// let config = Config { stop_words: ["the".to_owned()].into(), ..Default::default() };
    /// let query = AnalyzedQuery::new("the ranking functions", &config);
    /// assert_eq!(query.to_string(), "function rank");
    /// ```
    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.query.analyze", level = "info", skip_all, fields(bytes = query.len())))]
    pub fn new(query: &str, config: &Config) -> Self {
        let profile = AnalyzerProfile::for_file_type(FileType::UnknownText);
        Self::from_frequencies_and_phrases(
            query,
            n_gram_transform(query, config),
            parse_quoted_phrases(query, |phrase| {
                content_tokens_for_query(profile, phrase, config)
            }),
        )
    }

    /// Analyzes `query` as source code, without adding any terms.
    ///
    /// Words are lowercased. Compound names also yield their joined form and their
    /// parts. Nothing is stemmed, stop words stay, and `config.n_grams` is ignored.
    /// `config.stop_words` only decides which words become a [`Mention::anchor`].
    ///
    /// ```
    /// use repo_reaper_query::AnalyzedQuery;
    /// use repo_reaper_tokenizer::Config;
    ///
    /// let config = Config { stop_words: ["the".to_owned()].into(), ..Default::default() };
    /// let query = AnalyzedQuery::new_code_search("the read_packet", &config);
    /// assert_eq!(query.to_string(), "packet read read_packet readpacket the");
    /// ```
    pub fn new_code_search(query: &str, config: &Config) -> Self {
        Self::new_code_search_with_expansion(query, config, QueryExpansionConfig::default())
    }

    /// Analyzes `query` like [`new_code_search`](Self::new_code_search), then expands abbreviations.
    ///
    /// Expansion needs `expansion.controlled` and an intent that
    /// [allows it](QueryIntent::allows_controlled_expansion). Each added term weighs
    /// 0.35. If the query already holds the term, its weight grows by 0.35 instead.
    ///
    /// ```
    /// use repo_reaper_query::{AnalyzedQuery, QueryExpansionConfig, QueryTermProvenance};
    /// use repo_reaper_tokenizer::Config;
    ///
    /// let config = Config::default();
    /// let expansion = QueryExpansionConfig { controlled: true, ..Default::default() };
    /// let query = AnalyzedQuery::new_code_search_with_expansion("db", &config, expansion);
    /// let (term, added) = query.terms().next().unwrap();
    /// assert_eq!(term.0, "database");
    /// assert_eq!(added.weight, 0.35);
    /// assert_eq!(added.provenance, QueryTermProvenance::ControlledExpansion);
    ///
    /// // Paths are taken literally.
    /// let path = AnalyzedQuery::new_code_search_with_expansion("src/db.rs", &config, expansion);
    /// assert_eq!(path.to_string(), "db rs src");
    /// ```
    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.query.code", level = "info", skip_all, fields(bytes = query.len())))]
    pub fn new_code_search_with_expansion(
        query: &str,
        config: &Config,
        expansion: QueryExpansionConfig,
    ) -> Self {
        let intent = classify_query_intent(query);
        let profile = AnalyzerProfile::code_search();
        let mut hints = CodeHints::with_stop_words(query, Some(&config.stop_words));
        let mut symbol = hints::SourceSymbol::default();
        let mut frequencies = HashMap::<Term, u32>::with_capacity((query.len() / 16).clamp(4, 256));
        profile
            .analyzer_for(AnalyzerField::Content)
            .for_each_source_token(query, config, |source, word| {
                hints.note_component(source, word, &mut symbol);
                if let Some(n) = frequencies.get_mut(word) {
                    *n = n.saturating_add(1);
                } else {
                    frequencies.insert(Term(word.to_owned()), 1);
                }
            });

        let mut terms = original_terms(frequencies);
        if expansion.controlled && intent.allows_controlled_expansion() {
            expand_abbreviations(&mut terms);
        }
        Self::from_parts(
            query.to_owned(),
            intent,
            terms,
            parse_quoted_phrases(query, |phrase| {
                content_tokens_for_query(profile, phrase, config)
            }),
            OnceLock::from(hints),
        )
    }

    /// Builds a query from analyzed term counts, without phrases.
    ///
    /// The intent is classified from `original_text`. The text is not analyzed for
    /// terms, and terms with a count of 0 are dropped.
    ///
    /// ```
    /// use std::collections::HashMap;
    /// use repo_reaper_query::AnalyzedQuery;
    /// use repo_reaper_types::Term;
    ///
    /// let counts = HashMap::from([(Term("scan".into()), 2), (Term("unused".into()), 0)]);
    /// let query = AnalyzedQuery::from_frequencies("scan scan", counts);
    /// assert_eq!(query.len(), 1);
    /// assert_eq!(query.terms().next().unwrap().1.weight, 2.0);
    /// ```
    pub fn from_frequencies(
        original_text: impl Into<String>,
        frequencies: HashMap<Term, u32>,
    ) -> Self {
        Self::from_frequencies_and_phrases(original_text, frequencies, Vec::new())
    }

    /// Builds a query from analyzed term counts and phrases.
    ///
    /// The intent is classified from `original_text`. Phrases are stored as given
    /// and are not checked against the text or the terms.
    ///
    /// ```
    /// use std::collections::HashMap;
    /// use repo_reaper_query::{AnalyzedQuery, QueryPhrase};
    /// use repo_reaper_types::Term;
    ///
    /// let terms = vec![Term("ranked".into()), Term("search".into())];
    /// let counts = terms.iter().cloned().map(|term| (term, 1)).collect::<HashMap<_, _>>();
    /// let phrase = QueryPhrase { raw: "ranked search".into(), terms };
    /// let query = AnalyzedQuery::from_frequencies_and_phrases(
    ///     r#""ranked search""#,
    ///     counts,
    ///     vec![phrase.clone()],
    /// );
    /// assert_eq!(query.phrases(), [phrase]);
    /// ```
    pub fn from_frequencies_and_phrases(
        original_text: impl Into<String>,
        frequencies: HashMap<Term, u32>,
        phrases: Vec<QueryPhrase>,
    ) -> Self {
        let original_text = original_text.into();
        let intent = classify_query_intent(&original_text);
        Self::from_frequencies_and_phrases_with_intent(original_text, intent, frequencies, phrases)
    }

    /// Builds a query from term counts and phrases with an `intent` chosen by the caller.
    ///
    /// Terms with a count of 0 are dropped. The others weigh as much as their count.
    ///
    /// ```
    /// use std::collections::HashMap;
    /// use repo_reaper_query::{AnalyzedQuery, QueryIntent};
    /// use repo_reaper_types::Term;
    ///
    /// let query = AnalyzedQuery::from_frequencies_and_phrases_with_intent(
    ///     "scan",
    ///     QueryIntent::Identifier,
    ///     HashMap::from([(Term("scan".into()), 3)]),
    ///     Vec::new(),
    /// );
    /// assert_eq!(query.intent(), QueryIntent::Identifier);
    /// assert_eq!(query.terms().next().unwrap().1.weight, 3.0);
    /// ```
    pub fn from_frequencies_and_phrases_with_intent(
        original_text: impl Into<String>,
        intent: QueryIntent,
        frequencies: HashMap<Term, u32>,
        phrases: Vec<QueryPhrase>,
    ) -> Self {
        Self::from_parts(
            original_text.into(),
            intent,
            original_terms(frequencies),
            phrases,
            OnceLock::new(),
        )
    }

    /// Builds a query from term weights, classifying the intent from `original_text`.
    ///
    /// Weights that are zero, negative or NaN are dropped. Every kept term has a
    /// frequency of 1, and there are no phrases.
    ///
    /// ```
    /// use std::collections::HashMap;
    /// use repo_reaper_query::AnalyzedQuery;
    /// use repo_reaper_types::Term;
    ///
    /// let weights = HashMap::from([(Term("scan".into()), 0.5), (Term("noise".into()), -1.0)]);
    /// let query = AnalyzedQuery::from_weights("scan", weights);
    /// let (term, info) = query.terms().next().unwrap();
    /// assert_eq!((term.0.as_str(), info.frequency, info.weight), ("scan", 1, 0.5));
    /// assert_eq!(query.len(), 1);
    /// ```
    pub fn from_weights(original_text: impl Into<String>, weights: HashMap<Term, f64>) -> Self {
        let original_text = original_text.into();
        let intent = classify_query_intent(&original_text);
        Self::from_weights_with_intent(original_text, intent, weights)
    }

    /// Builds a query from term weights with an `intent` chosen by the caller.
    ///
    /// Weights are filtered as in [`from_weights`](Self::from_weights).
    ///
    /// ```
    /// use std::collections::HashMap;
    /// use repo_reaper_query::{AnalyzedQuery, QueryIntent};
    /// use repo_reaper_types::Term;
    ///
    /// let query = AnalyzedQuery::from_weights_with_intent(
    ///     "scan",
    ///     QueryIntent::Config,
    ///     HashMap::from([(Term("scan".into()), 0.5)]),
    /// );
    /// assert_eq!(query.intent(), QueryIntent::Config);
    /// assert_eq!(query.to_string(), "scan");
    /// ```
    pub fn from_weights_with_intent(
        original_text: impl Into<String>,
        intent: QueryIntent,
        weights: HashMap<Term, f64>,
    ) -> Self {
        let terms = weights
            .into_iter()
            .filter(|(_, weight)| *weight > 0.0)
            .map(|(term, weight)| {
                (
                    term,
                    QueryTerm {
                        frequency: 1,
                        weight,
                        provenance: QueryTermProvenance::Original,
                    },
                )
            })
            .collect();

        Self::from_parts(
            original_text.into(),
            intent,
            terms,
            Vec::new(),
            OnceLock::new(),
        )
    }

    fn from_parts(
        original_text: String,
        intent: QueryIntent,
        mut terms: Vec<(Term, QueryTerm)>,
        phrases: Vec<QueryPhrase>,
        hints: OnceLock<CodeHints>,
    ) -> Self {
        terms.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        Self {
            len: terms.len(),
            analysis: Arc::new(QueryAnalysis {
                original_text,
                hints,
                intent,
                phrases,
                terms,
            }),
            implicit_proximity: true,
            feedback: BTreeMap::new(),
        }
    }

    /// Returns the text the query was built from, unchanged.
    ///
    /// ```
    /// use repo_reaper_query::AnalyzedQuery;
    /// use repo_reaper_tokenizer::Config;
    ///
    /// let config = Config::default();
    /// let query = AnalyzedQuery::new_code_search(" Read  Packet ", &config);
    /// assert_eq!(query.original_text(), " Read  Packet ");
    /// ```
    pub fn original_text(&self) -> &str {
        &self.analysis.original_text
    }

    /// Returns the evidence found in the original text.
    ///
    /// Lexical evidence depends only on the original text and analysis configuration.
    /// Expanded queries can reuse it even when their term weights change.
    ///
    /// Queries built by the code search constructors already hold it. Others parse
    /// the text with [`CodeHints::parse`] on the first call and keep the result.
    /// Clones share this analysis, even when cloned before the first call.
    ///
    /// ```
    /// use std::collections::HashMap;
    /// use repo_reaper_query::AnalyzedQuery;
    ///
    /// let query = AnalyzedQuery::from_weights("see lib/parse.rs:80", HashMap::new());
    /// assert_eq!(query.code_hints().paths["parse.rs"], ["lib/parse.rs"]);
    /// ```
    #[inline]
    pub fn code_hints(&self) -> &CodeHints {
        self.analysis
            .hints
            .get_or_init(|| CodeHints::parse(self.original_text()))
    }

    /// Restrict proximity scoring to quoted phrases when an upstream search
    /// has already selected short windows around each match.
    ///
    /// This only clears the flag that rankers read through
    /// [`allows_implicit_proximity`](Self::allows_implicit_proximity). It cannot be undone.
    ///
    /// ```
    /// use std::collections::HashMap;
    /// use repo_reaper_query::AnalyzedQuery;
    ///
    /// let mut query = AnalyzedQuery::from_weights("ranked search", HashMap::new());
    /// query.restrict_to_explicit_phrases();
    /// assert!(!query.allows_implicit_proximity());
    /// ```
    pub fn restrict_to_explicit_phrases(&mut self) {
        self.implicit_proximity = false;
    }

    /// Returns whether unquoted terms may be scored by how close together they occur.
    ///
    /// True until [`restrict_to_explicit_phrases`](Self::restrict_to_explicit_phrases) is called.
    ///
    /// ```
    /// use std::collections::HashMap;
    /// use repo_reaper_query::AnalyzedQuery;
    ///
    /// let query = AnalyzedQuery::from_weights("ranked search", HashMap::new());
    /// assert!(query.allows_implicit_proximity());
    /// ```
    pub fn allows_implicit_proximity(&self) -> bool {
        self.implicit_proximity
    }

    /// Returns the intent classified or supplied when the query was built.
    ///
    /// ```
    /// use std::collections::HashMap;
    /// use repo_reaper_query::{AnalyzedQuery, QueryIntent};
    ///
    /// let query = AnalyzedQuery::from_weights("src/lexer.rs", HashMap::new());
    /// assert_eq!(query.intent(), QueryIntent::Path);
    /// ```
    pub fn intent(&self) -> QueryIntent {
        self.analysis.intent
    }

    /// Iterates over the distinct terms in lexicographic order, including added ones.
    ///
    /// ```
    /// use repo_reaper_query::AnalyzedQuery;
    /// use repo_reaper_tokenizer::Config;
    ///
    /// let config = Config::default();
    /// let query = AnalyzedQuery::new_code_search("scan packet scan", &config);
    /// let counts: Vec<_> = query.terms().map(|(term, info)| (term.0.as_str(), info.frequency)).collect();
    /// assert_eq!(counts, [("packet", 1), ("scan", 2)]);
    /// ```
    pub fn terms(&self) -> impl Iterator<Item = (&Term, &QueryTerm)> {
        // Feedback entries replace matching originals and add new keys in order.
        let mut original = self.analysis.terms.iter().peekable();
        let mut feedback = self.feedback.iter().peekable();
        std::iter::from_fn(move || {
            if let Some(&(key, _)) = feedback.peek()
                && original.peek().is_none_or(|(term, _)| term >= key)
            {
                original.next_if(|(term, _)| term == key);
                return feedback.next();
            }
            original.next().map(|(term, info)| (term, info))
        })
    }

    /// Returns the quoted phrases in text order.
    ///
    /// Phrases with fewer than two terms and text after an unclosed quote are left out.
    ///
    /// ```
    /// use repo_reaper_query::AnalyzedQuery;
    /// use repo_reaper_tokenizer::Config;
    ///
    /// let config = Config::default();
    /// let query = AnalyzedQuery::new_code_search(r#""open file" "single" "not closed"#, &config);
    /// assert_eq!(query.phrases().len(), 1);
    /// assert_eq!(query.phrases()[0].raw, "open file");
    /// ```
    pub fn phrases(&self) -> &[QueryPhrase] {
        &self.analysis.phrases
    }

    /// Adds weighted terms, usually taken from the best results of a first search.
    ///
    /// A term already in the query gains the weight and keeps its frequency and
    /// provenance. Zero and negative weights are skipped. Weights must not be NaN.
    ///
    /// ```
    /// use std::collections::HashMap;
    /// use repo_reaper_query::{AnalyzedQuery, QueryTermProvenance};
    /// use repo_reaper_types::Term;
    ///
    /// let mut query = AnalyzedQuery::from_weights("scan", HashMap::from([(Term("scan".into()), 1.0)]));
    /// query.add_feedback_terms(HashMap::from([(Term("scan".into()), 0.5), (Term("token".into()), 0.25)]));
    ///
    /// let terms: Vec<_> = query.terms().map(|(_, info)| (info.weight, info.provenance)).collect();
    /// assert_eq!(
    ///     terms,
    ///     [(1.5, QueryTermProvenance::Original), (0.25, QueryTermProvenance::Feedback)]
    /// );
    /// ```
    pub fn add_feedback_terms(&mut self, weights: HashMap<Term, f64>) {
        let original = &self.analysis.terms;
        for (term, weight) in weights {
            if weight <= 0.0 {
                continue;
            }
            let row = self.feedback.entry(term).or_insert_with_key(|key| {
                match original.binary_search_by(|(term, _)| term.cmp(key)) {
                    Ok(index) => original[index].1,
                    Err(_) => {
                        self.len += 1;
                        QueryTerm {
                            frequency: 1,
                            weight: 0.0,
                            provenance: QueryTermProvenance::Feedback,
                        }
                    }
                }
            });
            row.weight += weight;
        }
    }

    /// Returns whether the query has no terms. The original text may still be nonempty.
    ///
    /// ```
    /// use repo_reaper_query::AnalyzedQuery;
    /// use repo_reaper_tokenizer::Config;
    ///
    /// let config = Config { stop_words: ["the".to_owned()].into(), ..Default::default() };
    /// let query = AnalyzedQuery::new("the", &config);
    /// assert!(query.is_empty());
    /// assert_eq!(query.original_text(), "the");
    /// ```
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the number of distinct terms, including added ones.
    ///
    /// ```
    /// use repo_reaper_query::AnalyzedQuery;
    /// use repo_reaper_tokenizer::Config;
    ///
    /// let config = Config::default();
    /// let query = AnalyzedQuery::new_code_search("scan packet scan", &config);
    /// assert_eq!(query.len(), 2);
    /// ```
    pub fn len(&self) -> usize {
        self.len
    }
}

impl QueryIntent {
    /// Returns whether abbreviations may be expanded for this intent.
    ///
    /// Paths and identifiers are taken literally, so they return false.
    ///
    /// ```
    /// use repo_reaper_query::QueryIntent;
    ///
    /// assert!(QueryIntent::NaturalLanguage.allows_controlled_expansion());
    /// assert!(!QueryIntent::Path.allows_controlled_expansion());
    /// ```
    pub fn allows_controlled_expansion(self) -> bool {
        matches!(
            self,
            Self::NaturalLanguage | Self::ErrorMessage | Self::Config
        )
    }
}

impl QueryTermProvenance {
    /// Returns the snake case label used in score explanations.
    ///
    /// ```
    /// use repo_reaper_query::QueryTermProvenance;
    ///
    /// assert_eq!(QueryTermProvenance::ControlledExpansion.as_str(), "controlled_expansion");
    /// ```
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Original => "original",
            Self::ControlledExpansion => "controlled_expansion",
            Self::Feedback => "feedback",
        }
    }
}

/// Guesses what a query looks for from its spelling alone.
///
/// Surrounding whitespace is ignored. The first matching rule wins:
///
/// 1. `Config`: contains `cargo.toml`, `package.json`, `config`, `setting` or `env`
///    in any case, contains `=`, or contains `:` and no whitespace.
/// 2. `Path`: contains a slash or backslash, or is one word with a file extension.
/// 3. `ErrorMessage`: contains `"` or a phrase such as `error:`, `panic` or
///    `not found`, or has six or more words and one of ``: ' ` ( )``.
/// 4. `Identifier`: one word with an underscore, a hyphen or an uppercase letter.
/// 5. `NaturalLanguage`: everything else.
///
/// The words in rule 1 match anywhere, so `envelope` counts as configuration.
///
/// ```
/// use repo_reaper_query::{QueryIntent, classify_query_intent};
///
/// assert_eq!(classify_query_intent("lexer.c"), QueryIntent::Path);
/// assert_eq!(classify_query_intent("BM25Params"), QueryIntent::Identifier);
/// assert_eq!(classify_query_intent("failed to open index"), QueryIntent::ErrorMessage);
/// assert_eq!(classify_query_intent("config/app.rs"), QueryIntent::Config);
/// assert_eq!(classify_query_intent("how scoring works"), QueryIntent::NaturalLanguage);
/// ```
pub fn classify_query_intent(query: &str) -> QueryIntent {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return QueryIntent::NaturalLanguage;
    }
    let lowercase;
    let lower = if trimmed.bytes().any(|b| b.is_ascii_uppercase()) {
        lowercase = trimmed.to_ascii_lowercase();
        &lowercase
    } else {
        trimmed
    };

    if looks_config_like(trimmed, lower) {
        return QueryIntent::Config;
    }
    if looks_path_like(trimmed) {
        return QueryIntent::Path;
    }
    if looks_error_like(trimmed, lower) {
        return QueryIntent::ErrorMessage;
    }
    if looks_identifier_like(trimmed) {
        return QueryIntent::Identifier;
    }

    QueryIntent::NaturalLanguage
}

fn looks_path_like(query: &str) -> bool {
    query.contains(['/', '\\'])
        || (!query.contains(char::is_whitespace)
            && query.rsplit_once('.').is_some_and(|(stem, ext)| {
                !stem.is_empty()
                    && (1..=16).contains(&ext.len())
                    && ext.as_bytes()[0].is_ascii_alphabetic()
                    && ext.bytes().all(|c| c.is_ascii_alphanumeric())
            }))
}

fn looks_identifier_like(query: &str) -> bool {
    query
        .chars()
        .all(repo_reaper_tokenizer::identifier::is_lexeme_char)
        && query
            .chars()
            .any(|character| character == '_' || character == '-' || character.is_uppercase())
}

fn looks_error_like(query: &str, lower: &str) -> bool {
    query.contains('"')
        || lower.contains("error:")
        || lower.contains("panic")
        || lower.contains("failed to")
        || lower.contains("exception")
        || lower.contains("not found")
        || query.split_whitespace().count() >= 6
            && query
                .chars()
                .any(|character| matches!(character, ':' | '\'' | '`' | '(' | ')'))
}

fn looks_config_like(query: &str, lower: &str) -> bool {
    lower.contains("cargo.toml")
        || lower.contains("package.json")
        || lower.contains("config")
        || lower.contains("setting")
        || lower.contains("env")
        || query.contains('=')
        || query.contains(':') && !query.contains(char::is_whitespace)
}

fn original_terms(frequencies: HashMap<Term, u32>) -> Vec<(Term, QueryTerm)> {
    frequencies
        .into_iter()
        .filter(|(_, frequency)| *frequency > 0)
        .map(|(term, frequency)| {
            (
                term,
                QueryTerm {
                    frequency,
                    weight: frequency as f64,
                    provenance: QueryTermProvenance::Original,
                },
            )
        })
        .collect()
}

fn expand_abbreviations(terms: &mut Vec<(Term, QueryTerm)>) {
    let mut additions = Vec::new();
    for (term, _) in terms.iter() {
        for &word in expansions_for(&term.0) {
            if !additions.contains(&word) {
                additions.push(word);
            }
        }
    }
    for word in additions {
        if let Some((_, info)) = terms.iter_mut().find(|(term, _)| term.0 == word) {
            info.weight += 0.35;
        } else {
            terms.push((
                Term(word.to_owned()),
                QueryTerm {
                    frequency: 1,
                    weight: 0.35,
                    provenance: QueryTermProvenance::ControlledExpansion,
                },
            ));
        }
    }
}

fn expansions_for(term: &str) -> &'static [&'static str] {
    match term {
        "db" => &["database"],
        "auth" => &["authentication", "authorization"],
        "cfg" | "config" => &["configuration"],
        "repo" => &["repository"],
        "err" => &["error"],
        "msg" => &["message"],
        "req" => &["request"],
        "res" => &["response", "result"],
        _ => &[],
    }
}

fn parse_quoted_phrases(query: &str, analyzer: impl Fn(&str) -> Vec<String>) -> Vec<QueryPhrase> {
    let mut phrases = Vec::new();
    let mut remaining = query;

    while let Some(start) = remaining.find('"') {
        let after_start = &remaining[start + 1..];
        let Some(end) = after_start.find('"') else {
            break;
        };

        let raw = &after_start[..end];
        let terms = analyzer(raw).into_iter().map(Term).collect::<Vec<_>>();
        if terms.len() > 1 {
            phrases.push(QueryPhrase {
                raw: raw.to_string(),
                terms,
            });
        }

        remaining = &after_start[end + 1..];
    }

    phrases
}

fn content_tokens_for_query(
    profile: AnalyzerProfile,
    phrase: &str,
    config: &Config,
) -> Vec<String> {
    profile.analyze(AnalyzerField::Content, phrase, config)
}

impl std::fmt::Display for AnalyzedQuery {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut terms = self.terms().map(|(term, _)| term.0.as_str());
        if self.len() <= 1 {
            return f.write_str(terms.next().unwrap_or_default());
        }
        let mut parts = Vec::with_capacity(self.len());
        parts.extend(terms);
        f.write_str(&parts.join(" "))
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::{BTreeMap, HashMap, HashSet},
        ptr,
    };

    use repo_reaper_tokenizer::Config;
    use repo_reaper_types::Term;

    use super::{
        AnalyzedQuery, QueryExpansionConfig, QueryIntent, QueryTermProvenance,
        classify_query_intent,
    };

    quickcheck::quickcheck! {
        fn feedback_matches_materialized_weights(base: Vec<u8>, first: Vec<u8>, second: Vec<u8>) -> bool {
            let weights = |values: Vec<u8>| values.into_iter()
                .map(|n| (Term((n % 32).to_string()), 1.0))
                .collect::<HashMap<_, _>>();
            let mut query = AnalyzedQuery::from_weights("query", weights(base));
            let mut expected = query.terms()
                .map(|(term, row)| (term.clone(), row.weight))
                .collect::<BTreeMap<_, _>>();
            for batch in [weights(first), weights(second)] {
                for (term, weight) in &batch {
                    *expected.entry(term.clone()).or_default() += weight;
                }
                query.add_feedback_terms(batch);
            }
            query.len() == expected.len()
                && query.terms().map(|(term, row)| (term, &row.weight)).eq(&expected)
                && query.to_string() == expected.keys()
                    .map(|term| term.0.as_str()).collect::<Vec<_>>().join(" ")
        }

        fn component_flags_match_materialized_intersection(prefix: String, suffix: String) -> bool {
            use repo_reaper_tokenizer::{identifier_token_stream, lexemes};
            let text = format!("{prefix} packet port 端口\nreadPacket read_端口 {suffix}");
            let config = Config::default();
            let components = lexemes(&text)
                .filter(|word| word.contains('_') || word.as_bytes().windows(2).any(|pair|
                    pair[0].is_ascii_lowercase() && pair[1].is_ascii_uppercase()))
                .flat_map(identifier_token_stream)
                .collect::<HashSet<_>>();
            let query = AnalyzedQuery::new_code_search(&text, &config);
            query.code_hints().exact.iter().all(|(word, mention)|
                mention.component == (!mention.symbol && components.contains(word)))
        }

        fn borrowed_terms_match_the_materialized_token_stream(chunk:String, extra:String, repeats:u8) -> bool {
            let text = format!("{chunk} ").repeat(usize::from(repeats%16)) + &extra;
            let config = Config::default();
            let tokens=repo_reaper_tokenizer::AnalyzerProfile::code_search()
                .analyze(repo_reaper_types::AnalyzerField::Content,&text,&config);
            let mut expected=std::collections::BTreeMap::<Term,u32>::new();
            for token in tokens {
                *expected.entry(Term(token)).or_default()+=1;
            }
            let query=AnalyzedQuery::new_code_search(&text,&config);
            query.len()==expected.len() &&
                query.terms().all(|(term,row)| expected.get(term)==Some(&row.frequency)
                    && row.weight==f64::from(row.frequency)
                    && row.provenance==super::QueryTermProvenance::Original)
        }
    }

    #[test]
    fn code_evidence_requires_both_spellings_in_an_issue() {
        let config = Config::default();
        for text in ["Packet lost\nreadPacket", "read_packet\nPacket lost"] {
            let q = AnalyzedQuery::new_code_search(text, &config);
            let exact = &q.code_hints().exact;
            assert!(exact["packet"].component);
            assert!(!exact["lost"].component);
            assert!(!exact.contains_key("read"));
            assert!(exact.values().all(|m| !m.symbol || !m.component));
        }
        for text in ["packet readPacket", "packet\npacket", "packet\npacket-2"] {
            let q = AnalyzedQuery::new_code_search(text, &config);
            assert!(!q.code_hints().exact["packet"].component);
        }
    }

    #[test]
    fn classifies_query_intents() {
        for path in ["lexer.c", "file.EXT99", "Widget.swift", "data.sql"] {
            assert_eq!(classify_query_intent(path), QueryIntent::Path);
        }
        assert_ne!(classify_query_intent("release 3.12"), QueryIntent::Path);
        assert_eq!(
            classify_query_intent("src/ranking/bm25.rs"),
            QueryIntent::Path
        );
        assert_eq!(
            classify_query_intent("BM25HyperParams"),
            QueryIntent::Identifier
        );
        assert_eq!(
            classify_query_intent("failed to deserialize evaluation JSON data"),
            QueryIntent::ErrorMessage
        );
        assert_eq!(
            classify_query_intent("cargo.toml dependencies"),
            QueryIntent::Config
        );
        assert_eq!(
            classify_query_intent("how bm25 scoring works"),
            QueryIntent::NaturalLanguage
        );
    }

    #[test]
    fn controlled_expansion_is_downweighted_and_gated_by_intent() {
        let config = Config::default();
        let expansion = QueryExpansionConfig {
            controlled: true,
            ..Default::default()
        };
        let expanded =
            AnalyzedQuery::new_code_search_with_expansion("auth config", &config, expansion);
        let auth_weight = expanded
            .terms()
            .find(|(term, _)| **term == Term("auth".to_string()))
            .unwrap()
            .1
            .weight;
        let authentication_weight = expanded
            .terms()
            .find(|(term, _)| **term == Term("authentication".to_string()))
            .unwrap()
            .1
            .weight;

        assert!(authentication_weight < auth_weight);

        let path_query =
            AnalyzedQuery::new_code_search_with_expansion("src/auth.rs", &config, expansion);
        assert!(
            path_query
                .terms()
                .all(|(term, _)| term.0 != "authentication")
        );
    }

    #[test]
    fn feedback_keeps_the_original_code_analysis_and_local_proximity_setting() {
        let config = Config {
            stop_words: HashSet::from(["packet".to_owned()]),
            ..Default::default()
        };
        let query = AnalyzedQuery::new_code_search("\"packet lost\"\nreadPacket", &config);
        let mut expanded = query.clone();
        expanded.restrict_to_explicit_phrases();
        expanded.add_feedback_terms(HashMap::from([(Term("retry".into()), 0.5)]));

        assert!(ptr::eq(query.original_text(), expanded.original_text()));
        assert!(ptr::eq(query.phrases(), expanded.phrases()));
        assert!(ptr::eq(query.code_hints(), expanded.code_hints()));
        assert!(ptr::eq(
            query.terms().next().unwrap().0,
            expanded.terms().next().unwrap().0,
        ));
        let packet = &expanded.code_hints().exact["packet"];
        assert!(packet.component);
        assert!(!packet.anchor);
        assert!(!expanded.code_hints().exact.contains_key("retry"));
        assert!(query.allows_implicit_proximity());
        assert!(!expanded.allows_implicit_proximity());
    }

    #[test]
    fn expansions_merge_aliases_once_and_preserve_order_and_provenance() {
        let mut query = AnalyzedQuery::new_code_search_with_expansion(
            "config cfg configuration cfg db",
            &Config::default(),
            QueryExpansionConfig {
                controlled: true,
                feedback: false,
            },
        );
        query.add_feedback_terms(HashMap::from([
            (Term("database".into()), 0.5),
            (Term("audit".into()), 0.25),
            (Term("extra".into()), 0.0),
        ]));
        query.add_feedback_terms(HashMap::from([
            (Term("audit".into()), 0.25),
            (Term("cfg".into()), 0.5),
        ]));

        use QueryTermProvenance::{ControlledExpansion, Feedback, Original};
        let terms = query
            .terms()
            .map(|(term, info)| {
                (
                    term.0.as_str(),
                    info.frequency,
                    info.weight,
                    info.provenance,
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            terms,
            [
                ("audit", 1, 0.5, Feedback),
                ("cfg", 2, 2.5, Original),
                ("config", 1, 1.0, Original),
                ("configuration", 1, 1.35, Original),
                ("database", 1, 0.85, ControlledExpansion),
                ("db", 1, 1.0, Original),
            ]
        );
        assert_eq!(
            query.to_string(),
            "audit cfg config configuration database db"
        );
    }

    #[test]
    fn quoted_phrases_are_preserved_for_proximity_scoring() {
        let query = AnalyzedQuery::new_code_search("\"ranked search\" bm25", &Config::default());

        assert_eq!(query.phrases()[0].raw, "ranked search");
        assert_eq!(query.phrases()[0].terms.len(), 2);
    }
}
