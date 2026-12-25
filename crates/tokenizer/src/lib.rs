//! Tokenizers and field analyzers.
//!
//! Text is cut into [lexemes], lowercased, and split into identifier components.
//! [`FieldAnalyzer`] applies code or prose rules, [`AnalyzerProfile`] picks the rules
//! for a document field, and [`n_gram_transform`] counts the resulting terms.
//!
//! [`Config::default()`] keeps every word. Enable the `english-stop-words`
//! feature to also get `Config::with_english_stop_words()`, which filters
//! prose using the same list as the CLI.
//!
//! # Examples
//!
//! ```
//! use repo_reaper_tokenizer::{Config, FieldAnalyzer};
//!
//! let config = Config { stop_words: ["the".to_owned()].into(), ..Default::default() };
//! let text = "the HTTPSConnection";
//! assert_eq!(
//!     FieldAnalyzer::Code.analyze(text, &config),
//!     ["the", "httpsconnection", "https", "connection"]
//! );
//! assert_eq!(
//!     FieldAnalyzer::Prose.analyze(text, &config),
//!     ["httpsconnection", "https", "connect"]
//! );
//! ```

pub mod analyzer;
mod config;
pub mod identifier;
pub mod pipeline;

pub use analyzer::{AnalyzerProfile, FieldAnalyzer, TokenBuffer};
pub use config::{Config, DEFAULT_N_GRAMS};
pub use identifier::{
    IdentifierTokens, has_identifier_shape, identifier_token_stream, lexemes, tokenize_identifier,
};
pub use pipeline::{content_tokens, n_gram_transform};
