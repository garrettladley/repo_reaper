//! Tokenizers and field analyzers.
//!
//! Text is cut into [lexemes], lowercased, and split into identifier components.
//! [`FieldAnalyzer`] applies code or prose rules, [`AnalyzerProfile`] picks the rules
//! for a document field, and [`n_gram_transform`] counts the resulting terms.
//!
//! # Examples
//!
//! ```
//! use repo_reaper_tokenizer::{Config, FieldAnalyzer};
//! # use std::collections::HashSet;
//! # use rust_stemmers::{Algorithm, Stemmer};
//! # let config = Config {
//! #     n_grams: 1,
//! #     stemmer: Stemmer::create(Algorithm::English),
//! #     stop_words: HashSet::from(["the".to_owned()]),
//! # };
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
pub use config::Config;
pub use identifier::{
    IdentifierTokens, has_identifier_shape, identifier_token_stream, lexemes, tokenize_identifier,
};
pub use pipeline::{content_tokens, n_gram_transform};
