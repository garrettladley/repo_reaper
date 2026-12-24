//! Query analysis and expansion.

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

#[derive(Clone, Debug)]
pub struct AnalyzedQuery {
    original_text: String,
    hints: OnceLock<Arc<CodeHints>>,
    intent: QueryIntent,
    implicit_proximity: bool,
    terms: BTreeMap<Term, QueryTerm>,
    phrases: Vec<QueryPhrase>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QueryTerm {
    pub frequency: u32,
    pub weight: f64,
    pub provenance: QueryTermProvenance,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryIntent {
    Path,
    Identifier,
    NaturalLanguage,
    ErrorMessage,
    Config,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueryTermProvenance {
    Original,
    ControlledExpansion,
    Feedback,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct QueryExpansionConfig {
    pub controlled: bool,
    pub feedback: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueryPhrase {
    pub raw: String,
    pub terms: Vec<Term>,
}

impl AnalyzedQuery {
    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.query.analyze", level = "info", skip_all, fields(bytes = query.len())))]
    pub fn new(query: &str, config: &Config) -> Self {
        let profile = AnalyzerProfile::for_file_type(FileType::UnknownText);
        Self::from_frequencies_and_phrases_with_intent(
            query.to_string(),
            classify_query_intent(query),
            n_gram_transform(query, config),
            parse_quoted_phrases(query, |phrase| {
                content_tokens_for_query(profile, phrase, config)
            }),
        )
    }

    pub fn new_code_search(query: &str, config: &Config) -> Self {
        Self::new_code_search_with_expansion(query, config, QueryExpansionConfig::default())
    }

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

        let mut query = Self::from_frequencies_and_phrases_with_intent(
            query.to_string(),
            intent,
            frequencies,
            parse_quoted_phrases(query, |phrase| {
                content_tokens_for_query(profile, phrase, config)
            }),
        );
        query.hints = OnceLock::from(Arc::new(hints));
        if expansion.controlled && query.intent.allows_controlled_expansion() {
            let additions = controlled_expansions(query.terms.keys().map(|term| term.0.as_str()));
            query.add_weighted_terms(additions, QueryTermProvenance::ControlledExpansion);
        }

        query
    }

    pub fn from_frequencies(
        original_text: impl Into<String>,
        frequencies: HashMap<Term, u32>,
    ) -> Self {
        let original_text = original_text.into();
        Self::from_frequencies_and_phrases_with_intent(
            original_text.clone(),
            classify_query_intent(&original_text),
            frequencies,
            Vec::new(),
        )
    }

    pub fn from_frequencies_and_phrases(
        original_text: impl Into<String>,
        frequencies: HashMap<Term, u32>,
        phrases: Vec<QueryPhrase>,
    ) -> Self {
        let original_text = original_text.into();
        Self::from_frequencies_and_phrases_with_intent(
            original_text.clone(),
            classify_query_intent(&original_text),
            frequencies,
            phrases,
        )
    }

    pub fn from_frequencies_and_phrases_with_intent(
        original_text: impl Into<String>,
        intent: QueryIntent,
        frequencies: HashMap<Term, u32>,
        phrases: Vec<QueryPhrase>,
    ) -> Self {
        let terms = frequencies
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
            .collect();

        Self {
            original_text: original_text.into(),
            hints: OnceLock::new(),
            implicit_proximity: true,
            intent,
            terms,
            phrases,
        }
    }

    pub fn from_weights(original_text: impl Into<String>, weights: HashMap<Term, f64>) -> Self {
        let original_text = original_text.into();
        Self::from_weights_with_intent(
            original_text.clone(),
            classify_query_intent(&original_text),
            weights,
        )
    }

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

        Self {
            original_text: original_text.into(),
            hints: OnceLock::new(),
            implicit_proximity: true,
            intent,
            terms,
            phrases: Vec::new(),
        }
    }

    pub fn original_text(&self) -> &str {
        &self.original_text
    }

    /// Lexical evidence depends only on the original text and analysis configuration.
    /// Expanded queries can reuse it even when their term weights change.
    #[inline]
    pub fn code_hints(&self) -> &CodeHints {
        self.hints
            .get_or_init(|| Arc::new(CodeHints::parse(&self.original_text)))
    }

    /// Restrict proximity scoring to quoted phrases when an upstream search
    /// has already selected short windows around each match.
    pub fn restrict_to_explicit_phrases(&mut self) {
        self.implicit_proximity = false;
    }

    pub fn allows_implicit_proximity(&self) -> bool {
        self.implicit_proximity
    }

    pub fn intent(&self) -> QueryIntent {
        self.intent
    }

    pub fn terms(&self) -> impl Iterator<Item = (&Term, &QueryTerm)> {
        self.terms.iter()
    }

    pub fn phrases(&self) -> &[QueryPhrase] {
        &self.phrases
    }

    pub fn add_feedback_terms(&mut self, weights: HashMap<Term, f64>) {
        self.add_weighted_terms(weights, QueryTermProvenance::Feedback);
    }

    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn len(&self) -> usize {
        self.terms.len()
    }

    fn add_weighted_terms(&mut self, weights: HashMap<Term, f64>, provenance: QueryTermProvenance) {
        for (term, weight) in weights {
            if weight <= 0.0 {
                continue;
            }

            self.terms
                .entry(term)
                .and_modify(|existing| existing.weight += weight)
                .or_insert(QueryTerm {
                    frequency: 1,
                    weight,
                    provenance,
                });
        }
    }
}

impl QueryIntent {
    pub fn allows_controlled_expansion(self) -> bool {
        matches!(
            self,
            Self::NaturalLanguage | Self::ErrorMessage | Self::Config
        )
    }
}

impl QueryTermProvenance {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Original => "original",
            Self::ControlledExpansion => "controlled_expansion",
            Self::Feedback => "feedback",
        }
    }
}

pub fn classify_query_intent(query: &str) -> QueryIntent {
    let trimmed = query.trim();
    let lower = trimmed.to_ascii_lowercase();

    if looks_config_like(trimmed, &lower) {
        return QueryIntent::Config;
    }
    if looks_path_like(trimmed) {
        return QueryIntent::Path;
    }
    if looks_error_like(trimmed, &lower) {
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
        || lower.contains("configuration")
        || lower.contains("setting")
        || lower.contains("env")
        || query.contains('=')
        || query.contains(':') && !query.contains(char::is_whitespace)
}

fn controlled_expansions<'a>(terms: impl Iterator<Item = &'a str>) -> HashMap<Term, f64> {
    let mut expansions = HashMap::new();

    for term in terms {
        for expansion in expansions_for(term) {
            expansions.insert(Term(expansion.to_string()), 0.35);
        }
    }

    expansions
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
        let mut terms = self
            .terms
            .keys()
            .map(|term| term.0.as_str())
            .collect::<Vec<_>>();
        terms.sort_unstable();

        write!(f, "{}", terms.join(" "))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
    use repo_reaper_tokenizer::Config;
    use repo_reaper_types::Term;
    use rust_stemmers::{Algorithm, Stemmer};

    use super::{AnalyzedQuery, QueryExpansionConfig, QueryIntent, classify_query_intent};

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

    quickcheck::quickcheck! {
        fn component_flags_match_materialized_intersection(prefix: String, suffix: String) -> bool {
            use repo_reaper_tokenizer::{identifier_token_stream, lexemes};
            let text = format!("{prefix} packet port 端口\nreadPacket read_端口 {suffix}");
            let config = Config {
                stemmer: Stemmer::create(Algorithm::English),
                stop_words: HashSet::new(),
                n_grams: 1,
            };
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
            let config = Config {
                stemmer: Stemmer::create(Algorithm::English),
                stop_words: HashSet::new(),
                n_grams:1,
            };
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
        let config = test_config();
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
        let config = test_config();
        let expanded = AnalyzedQuery::new_code_search_with_expansion(
            "auth config",
            &config,
            QueryExpansionConfig {
                controlled: true,
                feedback: false,
            },
        );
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

        let path_query = AnalyzedQuery::new_code_search_with_expansion(
            "src/auth.rs",
            &config,
            QueryExpansionConfig {
                controlled: true,
                feedback: false,
            },
        );
        assert!(
            path_query
                .terms()
                .all(|(term, _)| term.0 != "authentication")
        );
    }

    #[test]
    fn quoted_phrases_are_preserved_for_proximity_scoring() {
        let query = AnalyzedQuery::new_code_search("\"ranked search\" bm25", &test_config());

        assert_eq!(query.phrases()[0].raw, "ranked search");
        assert_eq!(query.phrases()[0].terms.len(), 2);
    }
}
