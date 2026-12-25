//! Build, edit and query a fielded inverted index in memory.
//!
//! [`InvertedIndex`] pairs posting lists with a document catalog. Build one from
//! a directory, from any [`IndexCorpus`](repo_reaper_corpus::IndexCorpus) or from
//! a list of paths, then edit it in place as files change. It implements
//! [`RankedIndexReader`](repo_reaper_reader::RankedIndexReader), which the rankers
//! use.
//!
//! # Examples
//!
//! ```
//! # use std::{collections::HashSet, path::Path};
//! # use repo_reaper_index::InvertedIndex;
//! use repo_reaper_tokenizer::Config;
//! use repo_reaper_types::{DocumentField, Term};
//! # use rust_stemmers::{Algorithm, Stemmer};
//! # let config = Config {
//! #     n_grams: 1,
//! #     stemmer: Stemmer::create(Algorithm::English),
//! #     stop_words: HashSet::new(),
//! # };
//!
//! let dir = tempfile::tempdir()?;
//! std::fs::write(dir.path().join("retry.rs"), "// back off\nfn main() {}")?;
//! let index = InvertedIndex::new_fielded(dir.path(), &config, Some(dir.path()));
//!
//! let id = index.doc_id(Path::new("retry.rs")).unwrap();
//! let postings = index.get_postings(&Term("back".into())).unwrap();
//! let entry = postings.get(&id).unwrap();
//! assert_eq!(entry.field_term_freq(DocumentField::Comment), 1);
//! assert_eq!(entry.field_term_freq(DocumentField::Content), 1);
//! # Ok::<(), std::io::Error>(())
//! ```

mod fields;
mod inverted_index;
mod processed;
mod reader;

pub use inverted_index::{
    CorpusStats, IndexBuildResult, InvertedIndex, PostingOverlay, TermFrequencySummary,
};

/// Whether the `tree-sitter` feature is on, so a syntax parser finds symbols,
/// imports and similar fields in supported languages. Without it, a line
/// scanner finds only comments and string literals. Persisted indexes record
/// this, since the two extractors produce different postings.
pub const HAS_SYNTAX_PARSER: bool = cfg!(feature = "tree-sitter");
