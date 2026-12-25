//! Ranked search over an owned index.
//!
//! Searches borrow the same [`SearchEngine`] concurrently. Once the scoped
//! threads finish, the owner can update the index for the next batch.
//!
//! ```
//! use std::thread;
//!
//! use repo_reaper_engine::SearchEngine;
//! use repo_reaper_index::InvertedIndex;
//! use repo_reaper_query::AnalyzedQuery;
//! use repo_reaper_ranking::RankingAlgo;
//! # use std::path::Path;
//! # use repo_reaper_tokenizer::Config;
//! # let config = Config::default();
//!
//! let source = tempfile::tempdir()?;
//! let parser = source.path().join("parser.rs");
//! std::fs::write(&parser, "fn parse_header() {}")?;
//! let cache = source.path().join("cache.rs");
//! std::fs::write(&cache, "fn evict_entry() {}")?;
//!
//! let index = InvertedIndex::new_fielded(source.path(), &config, None::<&Path>);
//! let mut engine = SearchEngine::new(index);
//! let algo = RankingAlgo::Code;
//! let parse = AnalyzedQuery::new_code_search("parse header", &config);
//! let evict = AnalyzedQuery::new_code_search("evict entry", &config);
//!
//! thread::scope(|scope| {
//!     let headers = scope.spawn(|| engine.search(&algo, &parse, 10).unwrap());
//!     let entries = engine.search(&algo, &evict, 10).unwrap();
//!     assert_eq!(entries.0[0].doc_path, cache);
//!     assert_eq!(headers.join().unwrap().0[0].doc_path, parser);
//! });
//!
//! engine.index_mut().remove_document(&parser);
//! assert_eq!(engine.num_docs(), 1);
//! # Ok::<(), std::io::Error>(())
//! ```

use std::{collections::HashMap, path::Path};

use repo_reaper_event_log::IndexEvent;
use repo_reaper_index::InvertedIndex;
use repo_reaper_query::AnalyzedQuery;
use repo_reaper_ranking::{RankingAlgo, Scored};
use repo_reaper_tokenizer::Config;
use repo_reaper_types::Term;

/// Owns one in-memory index. The default engine starts empty.
///
/// Readers can share `&SearchEngine`. Updating the index requires `&mut SearchEngine`.
///
/// ```
/// use repo_reaper_engine::SearchEngine;
///
/// let engine = SearchEngine::default();
/// assert_eq!(engine.num_docs(), 0);
/// ```
///
/// A search and an update cannot borrow the same engine at the same time.
///
/// ```compile_fail,E0502
/// use repo_reaper_engine::SearchEngine;
///
/// let mut engine = SearchEngine::default();
/// std::thread::scope(|scope| {
///     scope.spawn(|| engine.num_docs());
///     engine.index_mut().remove_document(std::path::Path::new("old.rs"));
/// });
/// ```
#[derive(Debug, Default)]
pub struct SearchEngine {
    index: InvertedIndex,
}

impl SearchEngine {
    /// Takes ownership of an existing index.
    ///
    /// ```
    /// use repo_reaper_engine::SearchEngine;
    /// use repo_reaper_index::InvertedIndex;
    /// # use std::path::Path;
    ///
    /// let source = tempfile::tempdir()?;
    /// std::fs::write(source.path().join("a.txt"), "rust")?;
    /// let index = InvertedIndex::new(source.path(), |_| Default::default(), None::<&Path>);
    ///
    /// let engine = SearchEngine::new(index);
    /// assert_eq!(engine.num_docs(), 1);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn new(index: InvertedIndex) -> Self {
        Self { index }
    }

    /// Counts the documents currently indexed, including any that hold no terms.
    ///
    /// ```
    /// # use std::path::Path;
    /// # use repo_reaper_engine::SearchEngine;
    /// # use repo_reaper_index::InvertedIndex;
    /// let source = tempfile::tempdir()?;
    /// std::fs::write(source.path().join("a.txt"), "rust")?;
    /// std::fs::write(source.path().join("empty.txt"), "")?;
    /// let index = InvertedIndex::new(source.path(), |_| Default::default(), None::<&Path>);
    ///
    /// assert_eq!(SearchEngine::new(index).num_docs(), 2);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn num_docs(&self) -> usize {
        self.index.num_docs()
    }

    /// Ranks the index against `query` and returns at most `top_n` documents.
    ///
    /// Hits are ordered from highest to lowest score, and ties by ascending path.
    /// The result is `None`, never an empty list, when nothing matches, the query
    /// has no terms or `top_n` is 0.
    ///
    /// The index must have been built in a mode that suits `algo`. See
    /// [`RankingAlgo::index_mode`]. This is not checked.
    ///
    /// ```
    /// use repo_reaper_query::AnalyzedQuery;
    /// use repo_reaper_ranking::RankingAlgo;
    /// use repo_reaper_tokenizer::n_gram_transform;
    /// # use repo_reaper_engine::SearchEngine;
    /// # use std::path::Path;
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_tokenizer::Config;
    /// # let config = Config::default();
    /// let source = tempfile::tempdir()?;
    /// std::fs::write(source.path().join("once.txt"), "cache disk")?;
    /// std::fs::write(source.path().join("twice.txt"), "cache cache")?;
    /// std::fs::write(source.path().join("other.txt"), "network")?;
    /// let analyze = |text: &str| n_gram_transform(text, &config);
    /// let engine = SearchEngine::new(InvertedIndex::new(source.path(), analyze, None::<&Path>));
    /// let algo = RankingAlgo::BM25(Default::default());
    ///
    /// let hits = engine.search(&algo, &AnalyzedQuery::new("cache", &config), 10).unwrap();
    /// let paths: Vec<_> = hits.0.iter().map(|hit| hit.doc_path.as_path()).collect();
    /// assert_eq!(paths, [source.path().join("twice.txt"), source.path().join("once.txt")]);
    ///
    /// assert_eq!(engine.search(&algo, &AnalyzedQuery::new("absent", &config), 10), None);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "rr.search", level = "info", skip_all, fields(top_n = top_n))
    )]
    pub fn search(
        &self,
        algo: &RankingAlgo,
        query: &AnalyzedQuery,
        top_n: usize,
    ) -> Option<Scored> {
        algo.rank(&self.index, query, top_n)
    }

    /// Rereads the file at `path` and replaces its document, adding it if new.
    ///
    /// Removes the document if the file is binary or cannot be read.
    ///
    /// `path` is both opened and used as the document's key, so it must match the
    /// path stored in the index. An index built with a dropped prefix stores
    /// shortened paths, which will usually not match a path that can be opened.
    ///
    /// `fielded` selects the analysis and must match how the index was built. When
    /// true, `config` is used and `transform_fn` is ignored. When false,
    /// `transform_fn` maps the text to term counts and `config` is ignored.
    ///
    /// ```
    /// use repo_reaper_tokenizer::n_gram_transform;
    /// use repo_reaper_types::Term;
    /// # use repo_reaper_engine::SearchEngine;
    /// # use std::path::Path;
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_tokenizer::Config;
    /// # let config = Config::default();
    /// let source = tempfile::tempdir()?;
    /// let path = source.path().join("a.txt");
    /// std::fs::write(&path, "disk")?;
    /// let analyze = |text: &str| n_gram_transform(text, &config);
    /// let mut engine = SearchEngine::new(InvertedIndex::new(source.path(), analyze, None::<&Path>));
    ///
    /// std::fs::write(&path, "network")?;
    /// engine.update(&path, &analyze, &config, false);
    ///
    /// let count = |word: &str| engine.index().doc_freq(&Term(word.into()));
    /// assert_eq!(count("disk"), 0);
    /// assert_eq!(count("network"), 1);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn update<F>(&mut self, path: &Path, transform_fn: &F, config: &Config, fielded: bool)
    where
        F: Fn(&str) -> HashMap<Term, u32> + Sync,
    {
        if fielded {
            self.index.update_fielded(path, config);
        } else {
            self.index.update(path, transform_fn);
        }
    }

    /// Applies one file change to the index.
    ///
    /// Added and modified files both go through the same steps as
    /// [`update`](Self::update), with the same rules for `path`, `transform_fn`,
    /// `config` and `fielded`. A deletion removes the document without touching the
    /// filesystem, and does nothing if the path is not indexed. The event is not
    /// written to any log.
    ///
    /// ```
    /// use repo_reaper_event_log::IndexEvent;
    /// use repo_reaper_tokenizer::n_gram_transform;
    /// # use repo_reaper_engine::SearchEngine;
    /// # use repo_reaper_tokenizer::Config;
    /// # let config = Config::default();
    /// let source = tempfile::tempdir()?;
    /// let analyze = |text: &str| n_gram_transform(text, &config);
    /// let mut engine = SearchEngine::default();
    ///
    /// let path = source.path().join("a.txt");
    /// std::fs::write(&path, "cache")?;
    /// let added = IndexEvent::FileAdded { path: path.clone() };
    /// engine.apply_event(&added, &analyze, &config, false);
    /// assert_eq!(engine.num_docs(), 1);
    ///
    /// engine.apply_event(&IndexEvent::FileDeleted { path }, &analyze, &config, false);
    /// assert_eq!(engine.num_docs(), 0);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "rr.refresh", level = "info", skip_all)
    )]
    pub fn apply_event<F>(
        &mut self,
        event: &IndexEvent,
        transform_fn: &F,
        config: &Config,
        fielded: bool,
    ) where
        F: Fn(&str) -> HashMap<Term, u32> + Sync,
    {
        repo_reaper_event_log::apply_event(&mut self.index, event, transform_fn, config, fielded);
    }

    /// Borrows the index for inspection alongside other readers.
    ///
    /// ```
    /// # use repo_reaper_engine::SearchEngine;
    /// let engine = SearchEngine::default();
    /// assert_eq!(engine.index().documents().count(), 0);
    /// ```
    pub fn index(&self) -> &InvertedIndex {
        &self.index
    }

    /// Borrows the index exclusively for direct edits between searches.
    ///
    /// ```
    /// # use repo_reaper_engine::SearchEngine;
    /// # use repo_reaper_index::InvertedIndex;
    /// # use std::path::Path;
    /// let repo = tempfile::tempdir()?;
    /// let path = repo.path().join("a.rs");
    /// std::fs::write(&path, "rust")?;
    /// let index = InvertedIndex::new(repo.path(), |_| Default::default(), None::<&Path>);
    /// let mut engine = SearchEngine::new(index);
    /// engine.index_mut().remove_document(&path);
    /// assert_eq!(engine.num_docs(), 0);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn index_mut(&mut self) -> &mut InvertedIndex {
        &mut self.index
    }
}

#[cfg(test)]
mod tests {
    use std::{path::Path, thread};

    use repo_reaper_event_log::IndexEvent;
    use repo_reaper_index::InvertedIndex;
    use repo_reaper_query::AnalyzedQuery;
    use repo_reaper_ranking::RankingAlgo;
    use repo_reaper_tokenizer::{Config, n_gram_transform};

    use super::SearchEngine;

    #[test]
    fn scoped_searches_match_direct_ranking() {
        let engine = SearchEngine::new(InvertedIndex::from_documents(&[
            ("a.rs", &[("rust", 2)]),
            ("b.rs", &[("rust", 1), ("cargo", 1)]),
        ]));
        let algo = RankingAlgo::BM25(Default::default());
        let queries =
            ["rust", "cargo", "absent"].map(|q| AnalyzedQuery::new(q, &Config::default()));
        thread::scope(|scope| {
            let searches = queries
                .each_ref()
                .map(|query| scope.spawn(|| engine.search(&algo, query, 10)));
            for (query, reader) in queries.iter().zip(searches) {
                assert_eq!(reader.join().unwrap(), algo.rank(engine.index(), query, 10));
            }
        });
    }

    #[test]
    fn readers_see_edits_and_deletions_between_batches() {
        let source = tempfile::tempdir().unwrap();
        let path = source.path().join("a.rs");
        let config = Config::default();
        let transform = |text: &str| n_gram_transform(text, &config);
        let mut engine = SearchEngine::default();
        let algo = RankingAlgo::BM25(Default::default());
        let [old, new] = ["old", "new"].map(|word| AnalyzedQuery::new(word, &config));
        let matches = |engine: &SearchEngine| {
            thread::scope(|scope| {
                let previous = scope.spawn(|| engine.search(&algo, &old, 10));
                let current = engine.search(&algo, &new, 10);
                (previous.join().unwrap().is_some(), current.is_some())
            })
        };

        std::fs::write(&path, "old").unwrap();
        let added = IndexEvent::FileAdded { path: path.clone() };
        engine.apply_event(&added, &transform, &config, false);
        assert_eq!(matches(&engine), (true, false));

        std::fs::write(&path, "new").unwrap();
        engine.update(&path, &transform, &config, false);
        assert_eq!(matches(&engine), (false, true));

        engine.apply_event(
            &IndexEvent::FileDeleted { path },
            &transform,
            &config,
            false,
        );
        assert_eq!(matches(&engine), (false, false));
        assert_eq!(engine.num_docs(), 0);
    }

    #[test]
    fn fielded_updates_use_the_config_and_drop_unreadable_files() {
        let source = tempfile::tempdir().unwrap();
        let config = Config::default();
        let index = InvertedIndex::new_fielded(source.path(), &config, None::<&Path>);
        let mut engine = SearchEngine::new(index);
        let path = source.path().join("a.rs");
        let unused = |_: &str| panic!("plain transform used for a fielded index");
        let query = AnalyzedQuery::new_code_search("header", &config);

        std::fs::write(&path, "fn parse_header() {}").unwrap();
        engine.update(&path, &unused, &config, true);
        let hits = engine.search(&RankingAlgo::Code, &query, 1).unwrap();
        assert_eq!(hits.0[0].doc_path, path);

        std::fs::remove_file(&path).unwrap();
        engine.update(&path, &unused, &config, true);
        assert_eq!(engine.search(&RankingAlgo::Code, &query, 1), None);
    }
}
