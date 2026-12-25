//! Thread-safe ranked search over a live index.
//!
//! Use [`SearchEngine`] when independent handles need to search and update the
//! same index. Searches run concurrently and each update has exclusive access.
//!
//! If you control when updates run, keep the [`InvertedIndex`] and pass it to
//! [`RankingAlgo::rank`] by reference. Even parallel searches can borrow the
//! index without locks or reference counting. Once the threads finish, you
//! can update it directly.
//!
//! ```
//! use std::thread;
//!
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
//! let mut index = InvertedIndex::new_fielded(source.path(), &config, None::<&Path>);
//! let algo = RankingAlgo::Code;
//! let parse = AnalyzedQuery::new_code_search("parse header", &config);
//! let evict = AnalyzedQuery::new_code_search("evict entry", &config);
//!
//! thread::scope(|scope| {
//!     let headers = scope.spawn(|| algo.rank(&index, &parse, 10).unwrap());
//!     let entries = algo.rank(&index, &evict, 10).unwrap();
//!     assert_eq!(entries.0[0].doc_path, cache);
//!     assert_eq!(headers.join().unwrap().0[0].doc_path, parser);
//! });
//!
//! index.remove_document(&parser);
//! assert_eq!(index.num_docs(), 1);
//! # Ok::<(), std::io::Error>(())
//! ```

use std::{
    collections::HashMap,
    path::Path,
    sync::{Arc, RwLock},
};

use repo_reaper_event_log::IndexEvent;
use repo_reaper_index::InvertedIndex;
use repo_reaper_query::AnalyzedQuery;
use repo_reaper_ranking::{RankingAlgo, Scored};
use repo_reaper_tokenizer::Config;
use repo_reaper_types::Term;

/// A shared handle to one in-memory index.
///
/// The default engine starts with an empty index.
/// Clones share one index and see each other's updates. A panic during a
/// write poisons the lock, and every later access through any clone returns
/// a [`SearchEngineError`].
///
/// ```
/// use repo_reaper_engine::SearchEngine;
/// use repo_reaper_index::InvertedIndex;
/// # use std::path::Path;
///
/// let source = tempfile::tempdir()?;
/// let path = source.path().join("a.txt");
/// std::fs::write(&path, "rust")?;
/// let index = InvertedIndex::new(source.path(), |_| Default::default(), None::<&Path>);
///
/// let engine = SearchEngine::new(index);
/// let writer = engine.clone();
/// std::thread::spawn(move || writer.with_write(|index| index.remove_document(&path)))
///     .join()
///     .unwrap()?;
///
/// assert_eq!(engine.num_docs()?, 0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Default)]
pub struct SearchEngine {
    index: Arc<RwLock<InvertedIndex>>,
}

/// The index lock is poisoned because a thread panicked while writing.
///
/// The engine never clears the poison, so retrying fails the same way. Build a
/// new engine to recover. A panic while only reading does not poison the lock.
///
/// ```
/// use repo_reaper_engine::{SearchEngine, SearchEngineError};
///
/// let engine = SearchEngine::default();
/// let writer = engine.clone();
/// let crashed = std::thread::spawn(move || writer.with_write(|_| panic!("failed update"))).join();
///
/// assert!(crashed.is_err());
/// assert!(matches!(engine.num_docs(), Err(SearchEngineError::ReadLockPoisoned)));
/// assert!(matches!(engine.with_write(|_| ()), Err(SearchEngineError::WriteLockPoisoned)));
/// ```
#[derive(Debug, thiserror::Error)]
pub enum SearchEngineError {
    /// Returned by calls that only read the index, such as [`SearchEngine::search`].
    #[error("index lock poisoned while acquiring shared read access")]
    ReadLockPoisoned,
    /// Returned by calls that change the index, such as [`SearchEngine::update`].
    #[error("index lock poisoned while acquiring exclusive write access")]
    WriteLockPoisoned,
}

impl SearchEngine {
    /// Takes ownership of an index and shares it behind a read-write lock.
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
    /// assert_eq!(engine.num_docs()?, 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(index: InvertedIndex) -> Self {
        Self {
            index: Arc::new(RwLock::new(index)),
        }
    }

    /// Counts the documents currently indexed, including any that hold no terms.
    ///
    /// Fails only if the lock is poisoned.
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
    /// assert_eq!(SearchEngine::new(index).num_docs()?, 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn num_docs(&self) -> Result<usize, SearchEngineError> {
        self.with_read(InvertedIndex::num_docs)
    }

    /// Ranks the index against `query` and returns at most `top_n` documents.
    ///
    /// Hits are ordered from highest to lowest score, and ties by ascending path.
    /// The result is `None`, never an empty list, when nothing matches, the query
    /// has no terms or `top_n` is 0. Fails only if the lock is poisoned.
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
    /// let hits = engine.search(&algo, &AnalyzedQuery::new("cache", &config), 10)?.unwrap();
    /// let paths: Vec<_> = hits.0.iter().map(|hit| hit.doc_path.as_path()).collect();
    /// assert_eq!(paths, [source.path().join("twice.txt"), source.path().join("once.txt")]);
    ///
    /// assert_eq!(engine.search(&algo, &AnalyzedQuery::new("absent", &config), 10)?, None);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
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
    ) -> Result<Option<Scored>, SearchEngineError> {
        self.with_read(|index| algo.rank(index, query, top_n))
    }

    /// Rereads the file at `path` and replaces its document, adding it if new.
    ///
    /// A file that is binary or cannot be read is removed from the index, not reported as an
    /// error. The call fails only if the lock is poisoned. Searches wait while the
    /// file is read and analyzed.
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
    /// let engine = SearchEngine::new(InvertedIndex::new(source.path(), analyze, None::<&Path>));
    ///
    /// std::fs::write(&path, "network")?;
    /// engine.update(&path, &analyze, &config, false)?;
    ///
    /// let count = |word: &str| engine.with_read(|index| index.doc_freq(&Term(word.into())));
    /// assert_eq!(count("disk")?, 0);
    /// assert_eq!(count("network")?, 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn update<F>(
        &self,
        path: &Path,
        transform_fn: &F,
        config: &Config,
        fielded: bool,
    ) -> Result<(), SearchEngineError>
    where
        F: Fn(&str) -> HashMap<Term, u32> + Sync,
    {
        self.with_write(|index| {
            if fielded {
                index.update_fielded(path, config);
            } else {
                index.update(path, transform_fn);
            }
        })
    }

    /// Applies one file change to the index.
    ///
    /// Added and modified files both go through the same steps as
    /// [`update`](Self::update), with the same rules for `path`, `transform_fn`,
    /// `config` and `fielded`. A deletion removes the document without touching the
    /// filesystem, and does nothing if the path is not indexed. The event is not
    /// written to any log. Fails only if the lock is poisoned.
    ///
    /// ```
    /// use repo_reaper_event_log::IndexEvent;
    /// use repo_reaper_tokenizer::n_gram_transform;
    /// # use repo_reaper_engine::SearchEngine;
    /// # use repo_reaper_tokenizer::Config;
    /// # let config = Config::default();
    /// let source = tempfile::tempdir()?;
    /// let analyze = |text: &str| n_gram_transform(text, &config);
    /// let engine = SearchEngine::default();
    ///
    /// let path = source.path().join("a.txt");
    /// std::fs::write(&path, "cache")?;
    /// let added = IndexEvent::FileAdded { path: path.clone() };
    /// engine.apply_event(&added, &analyze, &config, false)?;
    /// assert_eq!(engine.num_docs()?, 1);
    ///
    /// engine.apply_event(&IndexEvent::FileDeleted { path }, &analyze, &config, false)?;
    /// assert_eq!(engine.num_docs()?, 0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "rr.refresh", level = "info", skip_all)
    )]
    pub fn apply_event<F>(
        &self,
        event: &IndexEvent,
        transform_fn: &F,
        config: &Config,
        fielded: bool,
    ) -> Result<(), SearchEngineError>
    where
        F: Fn(&str) -> HashMap<Term, u32> + Sync,
    {
        self.with_write(|index| {
            repo_reaper_event_log::apply_event(index, event, transform_fn, config, fielded)
        })
    }

    /// Runs `f` with exclusive access to the index and returns its result.
    ///
    /// Use it to make several changes that searches must see all at once. Calling
    /// any method of this engine or its clones inside `f` can deadlock or panic. If
    /// `f` panics, the lock is poisoned for good.
    ///
    /// ```
    /// # use std::path::Path;
    /// # use repo_reaper_engine::SearchEngine;
    /// # use repo_reaper_index::InvertedIndex;
    /// let source = tempfile::tempdir()?;
    /// let [a, b] = ["a.txt", "b.txt"].map(|name| source.path().join(name));
    /// std::fs::write(&a, "rust")?;
    /// std::fs::write(&b, "rust")?;
    /// let index = InvertedIndex::new(source.path(), |_| Default::default(), None::<&Path>);
    /// let engine = SearchEngine::new(index);
    ///
    /// let remaining = engine.with_write(|index| {
    ///     index.remove_document(&a);
    ///     index.remove_document(&b);
    ///     index.num_docs()
    /// })?;
    /// assert_eq!(remaining, 0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_write<T>(
        &self,
        f: impl FnOnce(&mut InvertedIndex) -> T,
    ) -> Result<T, SearchEngineError> {
        let mut index = self
            .index
            .write()
            .map_err(|_| SearchEngineError::WriteLockPoisoned)?;
        Ok(f(&mut index))
    }

    /// Runs `f` with shared access to the index and returns its result.
    ///
    /// Everything `f` reads comes from the same state of the index. Searches can run
    /// alongside it, but updates wait until it returns. Calling any method of this
    /// engine or its clones inside `f` can deadlock or panic.
    ///
    /// ```
    /// # use std::path::Path;
    /// # use repo_reaper_engine::SearchEngine;
    /// # use repo_reaper_index::InvertedIndex;
    /// let source = tempfile::tempdir()?;
    /// let path = source.path().join("a.txt");
    /// std::fs::write(&path, "rust")?;
    /// let index = InvertedIndex::new(source.path(), |_| Default::default(), None::<&Path>);
    /// let engine = SearchEngine::new(index);
    ///
    /// let indexed = engine.with_read(|index| {
    ///     index.documents().map(|document| document.path.clone()).collect::<Vec<_>>()
    /// })?;
    /// assert_eq!(indexed, [path]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_read<T>(
        &self,
        f: impl FnOnce(&InvertedIndex) -> T,
    ) -> Result<T, SearchEngineError> {
        let index = self
            .index
            .read()
            .map_err(|_| SearchEngineError::ReadLockPoisoned)?;
        Ok(f(&index))
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashMap,
        sync::{TryLockError, mpsc},
        thread,
        time::Duration,
    };

    use repo_reaper_event_log::IndexEvent;
    use repo_reaper_index::InvertedIndex;
    use repo_reaper_query::AnalyzedQuery;
    use repo_reaper_ranking::RankingAlgo;
    use repo_reaper_tokenizer::Config;
    use repo_reaper_types::Term;

    use crate::{SearchEngine, SearchEngineError};

    fn transform(content: &str) -> HashMap<Term, u32> {
        content
            .split_whitespace()
            .fold(HashMap::new(), |mut acc, word| {
                *acc.entry(Term(word.to_string())).or_insert(0) += 1;
                acc
            })
    }

    #[test]
    fn search_completes_while_another_reader_holds_the_index() {
        let engine = SearchEngine::new(InvertedIndex::from_documents(&[
            ("a.rs", &[("rust", 2)]),
            ("b.rs", &[("rust", 1)]),
        ]));
        let algo = RankingAlgo::BM25(Default::default());
        let query = AnalyzedQuery::new("rust", &Config::default());
        let (send, receive) = mpsc::channel();

        thread::scope(|scope| {
            engine
                .with_read(|index| {
                    scope.spawn(|| send.send(engine.search(&algo, &query, 10)).unwrap());
                    let hits = receive
                        .recv_timeout(Duration::from_secs(5))
                        .expect("search blocked on another reader")
                        .unwrap();
                    assert_eq!(hits, algo.rank(index, &query, 10));
                })
                .unwrap();
        });
    }

    #[test]
    fn write_excludes_readers_and_writers_on_other_handles() {
        let engine = SearchEngine::default();
        let other = engine.clone();
        engine
            .with_write(|_| {
                thread::scope(|scope| {
                    scope.spawn(|| {
                        assert!(matches!(
                            other.index.try_read(),
                            Err(TryLockError::WouldBlock)
                        ));
                        assert!(matches!(
                            other.index.try_write(),
                            Err(TryLockError::WouldBlock)
                        ));
                    });
                });
            })
            .unwrap();
    }

    #[test]
    fn clones_see_updates_and_deletions_in_search_results() {
        let source = tempfile::tempdir().unwrap();
        let path = source.path().join("a.rs");
        std::fs::write(&path, "old").unwrap();
        let engine = SearchEngine::new(InvertedIndex::new(
            source.path(),
            transform,
            None::<&std::path::Path>,
        ));
        let writer = engine.clone();
        let config = Config::default();
        let algo = RankingAlgo::BM25(Default::default());
        let search = |text| {
            engine
                .search(&algo, &AnalyzedQuery::new(text, &config), 10)
                .unwrap()
        };
        assert!(search("old").is_some());

        std::fs::write(&path, "new").unwrap();
        writer.update(&path, &transform, &config, false).unwrap();
        assert_eq!(search("old"), None);
        assert_eq!(search("new").unwrap().0[0].doc_path, path);

        let deleted = IndexEvent::FileDeleted { path };
        writer
            .apply_event(&deleted, &transform, &config, false)
            .unwrap();
        assert_eq!(search("new"), None);
        assert_eq!(engine.num_docs().unwrap(), 0);
    }

    #[test]
    fn only_a_writer_panic_poisons_access_across_clones() {
        let engine = SearchEngine::default();
        let other = engine.clone();
        thread::scope(|scope| {
            let reader = scope.spawn(|| other.with_read(|_| panic!("reader failed")));
            assert!(reader.join().is_err());
            assert_eq!(engine.num_docs().unwrap(), 0);

            let writer = scope.spawn(|| other.with_write(|_| panic!("writer failed")));
            assert!(writer.join().is_err());
        });

        let config = Config::default();
        let query = AnalyzedQuery::new("rust", &config);
        assert!(matches!(
            engine.search(&RankingAlgo::Code, &query, 10),
            Err(SearchEngineError::ReadLockPoisoned)
        ));
        let path = std::path::PathBuf::from("a.rs");
        assert!(matches!(
            engine.update(&path, &transform, &config, false),
            Err(SearchEngineError::WriteLockPoisoned)
        ));
        let deleted = IndexEvent::FileDeleted { path };
        assert!(matches!(
            engine.apply_event(&deleted, &transform, &config, false),
            Err(SearchEngineError::WriteLockPoisoned)
        ));
    }
}
