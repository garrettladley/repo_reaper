use std::collections::HashSet;

use rust_stemmers::{Algorithm, Stemmer};

/// Default number of tokens per term for [`n_gram_transform`](crate::n_gram_transform).
pub const DEFAULT_N_GRAMS: usize = 1;

/// Settings for prose analysis and n-gram counting.
///
/// The default counts single tokens, stems English words and keeps all stop
/// words. Code analysis ignores all three fields, and only
/// [`n_gram_transform`](crate::n_gram_transform) reads `n_grams`.
///
/// # Examples
///
/// ```
/// use repo_reaper_tokenizer::{Config, content_tokens};
///
/// let config = Config::default();
/// assert_eq!(config.n_grams, 1);
/// assert!(config.stop_words.is_empty());
/// assert_eq!(content_tokens("The running parsers", &config), ["the", "run", "parser"]);
///
/// let filtered = Config { stop_words: ["the".to_owned()].into(), ..config };
/// assert_eq!(content_tokens("The running parsers", &filtered), ["run", "parser"]);
/// ```
pub struct Config {
    /// Number of consecutive tokens in each counted term. Zero produces no terms.
    pub n_grams: usize,
    /// Reduces lowercase prose words and identifier components to their stems.
    pub stemmer: Stemmer,
    /// Words dropped from prose, compared after lowercasing and before stemming.
    /// Entries must be lowercase to match.
    pub stop_words: HashSet<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            n_grams: DEFAULT_N_GRAMS,
            stemmer: Stemmer::create(Algorithm::English),
            stop_words: HashSet::new(),
        }
    }
}

#[cfg(any(test, feature = "english-stop-words"))]
impl Config {
    /// Uses the CLI's English stop-word list with the other settings left at their defaults.
    ///
    /// Available with the `english-stop-words` feature.
    ///
    /// ```
    /// use repo_reaper_tokenizer::{Config, content_tokens};
    ///
    /// let config = Config::with_english_stop_words();
    /// assert_eq!(content_tokens("The running parsers", &config), ["run", "parser"]);
    /// ```
    pub fn with_english_stop_words() -> Self {
        Self {
            stop_words: stop_words::get(stop_words::LANGUAGE::English)
                .iter()
                .copied()
                .map(str::to_owned)
                .collect(),
            ..Self::default()
        }
    }
}
