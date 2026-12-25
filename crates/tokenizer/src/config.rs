use std::collections::HashSet;

use rust_stemmers::Stemmer;

/// Settings for prose analysis and n-gram counting.
///
/// Code analysis ignores all three fields, and only
/// [`n_gram_transform`](crate::n_gram_transform) reads `n_grams`.
///
/// # Examples
///
/// ```
/// use std::collections::HashSet;
///
/// use repo_reaper_tokenizer::{Config, content_tokens};
/// use rust_stemmers::{Algorithm, Stemmer};
///
/// let config = Config {
///     n_grams: 1,
///     stemmer: Stemmer::create(Algorithm::English),
///     stop_words: HashSet::from(["the".to_owned()]),
/// };
/// assert_eq!(content_tokens("The running parsers", &config), ["run", "parser"]);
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
