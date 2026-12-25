//! Prose tokens and n-gram counts for whole documents or queries.
//!
//! # Examples
//!
//! ```
//! use repo_reaper_tokenizer::{Config, pipeline::n_gram_transform};
//! # use std::collections::HashSet;
//! # use rust_stemmers::{Algorithm, Stemmer};
//! # let config = Config {
//! #     n_grams: 1,
//! #     stemmer: Stemmer::create(Algorithm::English),
//! #     stop_words: HashSet::from(["the".to_owned()]),
//! # };
//! let counts = n_gram_transform("The parser parsed the parser", &config);
//! assert_eq!(counts["parser"], 2);
//! assert_eq!(counts["pars"], 1);
//! ```

use std::collections::HashMap;

use repo_reaper_types::Term;

use crate::{Config, FieldAnalyzer};

/// Counts each run of [`Config::n_grams`] consecutive prose tokens in `content`.
///
/// Tokens come from [`content_tokens`] and are joined by one space. The map is
/// empty when `n_grams` is zero or exceeds the number of tokens. Stop words are
/// removed first, so the words around one become neighbours. The forms emitted
/// for a compound identifier also count as consecutive tokens.
///
/// # Examples
///
/// ```
/// use std::collections::HashSet;
///
/// use repo_reaper_tokenizer::{Config, n_gram_transform};
/// use rust_stemmers::{Algorithm, Stemmer};
///
/// let config = Config {
///     n_grams: 2,
///     stemmer: Stemmer::create(Algorithm::English),
///     stop_words: HashSet::from(["the".to_owned()]),
/// };
/// let counts = n_gram_transform("open the file, open file", &config);
/// assert_eq!(counts["open file"], 2);
/// assert_eq!(counts["file open"], 1);
/// assert_eq!(counts.len(), 2);
/// ```
#[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.ngrams", level = "trace", skip_all, fields(bytes = content.len(), n = config.n_grams)))]
pub fn n_gram_transform(content: &str, config: &Config) -> HashMap<Term, u32> {
    let mut counts: HashMap<Term, u32> = HashMap::new();
    match config.n_grams {
        0 => {}
        1 => FieldAnalyzer::Prose.for_each_token(content, config, |word| {
            if let Some(count) = counts.get_mut(word) {
                *count += 1;
            } else {
                counts.insert(Term(word.to_owned()), 1);
            }
        }),
        n => {
            for window in content_tokens(content, config).windows(n) {
                *counts.entry(Term(window.join(" "))).or_default() += 1;
            }
        }
    }
    counts
}

/// Returns the prose tokens of `content` in source order, keeping repeats.
///
/// This is [`FieldAnalyzer::Prose`] analysis. It ignores [`Config::n_grams`].
///
/// # Examples
///
/// ```
/// use repo_reaper_tokenizer::{Config, content_tokens};
/// # use std::collections::HashSet;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: HashSet::from(["the".to_owned()]),
/// # };
/// let tokens = content_tokens("The parsers call readFile", &config);
/// assert_eq!(tokens, ["parser", "call", "readfile", "read", "file"]);
/// ```
pub fn content_tokens(content: &str, config: &Config) -> Vec<String> {
    FieldAnalyzer::Prose.analyze(content, config)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
    use repo_reaper_types::Term;
    use rust_stemmers::{Algorithm, Stemmer};

    use crate::{Config, n_gram_transform};

    fn test_config(n_grams: usize) -> Config {
        Config {
            n_grams,
            stemmer: Stemmer::create(Algorithm::English),
            stop_words: stop_words::get(stop_words::LANGUAGE::English)
                .par_iter()
                .map(|word| word.to_string())
                .collect(),
        }
    }

    fn term_map(pairs: &[(&str, u32)]) -> HashMap<Term, u32> {
        pairs
            .iter()
            .map(|(s, c)| (Term(s.to_string()), *c))
            .collect()
    }

    #[test]
    fn unigrams_removes_stop_words_and_stems() {
        let result = n_gram_transform("The quick brown fox", &test_config(1));
        assert_eq!(result, term_map(&[("quick", 1), ("brown", 1), ("fox", 1)]));
    }

    #[test]
    fn unigrams_splits_on_punctuation_and_digits() {
        let result = n_gram_transform("Jumps over the lazy dog!123", &test_config(1));
        assert_eq!(
            result,
            term_map(&[("jump", 1), ("lazi", 1), ("dog", 1), ("123", 1)])
        );
    }

    #[test]
    fn unigrams_strips_special_characters() {
        let result = n_gram_transform("Rust 2023! @#%^&*", &test_config(1));
        assert_eq!(result, term_map(&[("rust", 1), ("2023", 1)]));
    }

    #[test]
    fn zero_width_returns_no_terms() {
        assert!(n_gram_transform("quick fox", &test_config(0)).is_empty());
    }

    #[test]
    fn empty_input_returns_empty_map() {
        assert_eq!(n_gram_transform("", &test_config(1)), HashMap::new());
    }

    #[test]
    fn bigrams_produces_sliding_window_pairs() {
        let result = n_gram_transform("The quick brown fox", &test_config(2));
        assert_eq!(result, term_map(&[("quick brown", 1), ("brown fox", 1)]));
    }

    #[test]
    fn ngram_larger_than_token_count_returns_empty() {
        // "The quick" → 1 token after stop word removal → no 3-grams possible
        assert_eq!(
            n_gram_transform("The quick", &test_config(3)),
            HashMap::new()
        );
    }

    #[test]
    fn empty_input_bigrams_returns_empty() {
        assert_eq!(n_gram_transform("", &test_config(2)), HashMap::new());
    }

    #[test]
    fn repeated_words_produce_correct_frequencies() {
        // "rust" x3 stems to "rust", "systems" stems to "system"
        let result = n_gram_transform("rust rust rust systems", &test_config(1));
        assert_eq!(result, term_map(&[("rust", 3), ("system", 1)]));
    }

    #[test]
    fn stop_words_excluded_before_frequency_counting() {
        let result = n_gram_transform("the the the quick brown", &test_config(1));
        assert_eq!(result, term_map(&[("quick", 1), ("brown", 1)]));
    }

    #[test]
    fn identifiers_emit_split_tokens_and_compounds() {
        let result = n_gram_transform(
            "let value = HTTPSConnection::parse2Json();",
            &test_config(1),
        );

        assert!(result.contains_key(&Term("httpsconnection".to_string())));
        assert!(result.contains_key(&Term("https".to_string())));
        assert!(result.contains_key(&Term("connect".to_string())));
        assert!(result.contains_key(&Term("parse2json".to_string())));
        assert!(result.contains_key(&Term("pars".to_string())));
        assert!(result.contains_key(&Term("2".to_string())));
        assert!(result.contains_key(&Term("json".to_string())));
    }

    #[test]
    fn split_query_terms_match_compound_identifiers() {
        let document = n_gram_transform("fn repo_reaper() {}", &test_config(1));
        let query = n_gram_transform("reaper", &test_config(1));

        for term in query.keys() {
            assert!(
                document.contains_key(term),
                "expected document tokens to contain query term {term:?}"
            );
        }
    }
}
