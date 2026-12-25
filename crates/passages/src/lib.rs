//! Localize ranked files without storing their source in the index.
//!
//! Each distinct query term earns its weight once in a focus window. The
//! display budget favors following context, such as a declaration's body.
//!
//! Build one [`PassageQuery`] per search, then call [`PassageQuery::select`]
//! on the text of each ranked file. The result borrows from that text.
//!
//! ```
//! use repo_reaper_passages::PassageQuery;
//! use repo_reaper_query::AnalyzedQuery;
//! use repo_reaper_tokenizer::{Config, FieldAnalyzer};
//!
//! let source = "\
//! fn connect() {}
//!
//! fn retry(backoff: Duration) {
//!     sleep(backoff);
//! }
//!
//! fn close() {}
//! ";
//! # use std::path::PathBuf;
//! # use repo_reaper_index::InvertedIndex;
//! # use repo_reaper_reader::IndexMode;
//! # use rust_stemmers::{Algorithm, Stemmer};
//! # let config = Config {
//! #     n_grams: 1,
//! #     stemmer: Stemmer::create(Algorithm::English),
//! #     stop_words: Default::default(),
//! # };
//! # let index = InvertedIndex::try_from_paths(
//! #     [PathBuf::from("src/net.rs")].into(),
//! #     |_| Ok::<_, std::io::Error>(source.to_owned()),
//! #     &config,
//! #     IndexMode::Ranked,
//! #     None,
//! # )?;
//! let query = AnalyzedQuery::new_code_search("retry backoff", &config);
//! let passage = PassageQuery::new(&index, &query, &config)
//!     .select(source, FieldAnalyzer::Code, 3)
//!     .unwrap();
//!
//! assert_eq!((passage.start.get(), passage.end.get()), (3, 5));
//! assert_eq!(
//!     passage.content,
//!     "fn retry(backoff: Duration) {\n    sleep(backoff);\n}\n"
//! );
//! # Ok::<(), std::io::Error>(())
//! ```

use std::{ops::ControlFlow, path::Path};

mod lines;
mod locations;
mod windows;
use lines::Lines;
use locations::Location;
use repo_reaper_one_indexed::OneIndexed;
use repo_reaper_query::AnalyzedQuery;
use repo_reaper_ranking::{MAX_PASSAGE_TERMS, passage_terms};
use repo_reaper_reader::RankedIndexReader;
pub use repo_reaper_search_kernel::LineBudget;
use repo_reaper_search_kernel::{QueryTerms, display_start};
use repo_reaper_text_kernel::advance_line;
use repo_reaper_tokenizer::{Config, FieldAnalyzer};
use windows::Windows;

/// Suggested line budget for one passage.
pub const DEFAULT_LINES: usize = 21;
/// Upper bound on the UTF-8 length of [`Passage::content`], whatever the line budget.
pub const MAX_BYTES: usize = 4096;

/// One contiguous slice with inclusive line numbers and a half-open byte range.
/// CRLF and final newlines are preserved.
///
/// All positions are relative to the text given to [`PassageQuery::select`] or
/// [`PassageQuery::select_in`], even when that text is a block of a larger file.
///
/// ```
/// use repo_reaper_passages::PassageQuery;
/// # use repo_reaper_query::AnalyzedQuery;
/// # use repo_reaper_tokenizer::{Config, FieldAnalyzer};
///
/// let source = "open();\r\nretry();\r\nclose();\r\n";
/// # use std::path::PathBuf;
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_reader::IndexMode;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
/// # let index = InvertedIndex::try_from_paths(
/// #     [PathBuf::from("src/net.rs")].into(),
/// #     |_| Ok::<_, std::io::Error>(source.to_owned()),
/// #     &config,
/// #     IndexMode::Ranked,
/// #     None,
/// # )?;
/// let query = AnalyzedQuery::new_code_search("retry", &config);
/// let passage = PassageQuery::new(&index, &query, &config)
///     .select(source, FieldAnalyzer::Code, 1)
///     .unwrap();
///
/// assert_eq!((passage.start.get(), passage.end.get()), (2, 2));
/// assert_eq!((passage.start_byte, passage.end_byte), (9, 19));
/// assert_eq!(passage.content, "retry();\r\n");
/// assert_eq!(passage.content, &source[passage.start_byte..passage.end_byte]);
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Passage<'s> {
    /// First line. Byte clipping can leave only part of it in `content`.
    pub start: OneIndexed,
    /// Last line included. It can be partial, like `start`.
    pub end: OneIndexed,
    /// Offset of the first byte of `content`, always on a character boundary.
    pub start_byte: usize,
    /// Offset just past the last byte of `content`.
    pub end_byte: usize,
    /// The selected text, at most [`MAX_BYTES`] long.
    pub content: &'s str,
    /// Distinct term and source-location evidence before byte clipping.
    ///
    /// This is the summed weight of the focus window, which can be narrower
    /// than the displayed lines. Zero means nothing matched. A referenced
    /// location adds more than all terms combined. Compare values only between
    /// passages from the same [`PassageQuery`].
    pub coverage: i32,
}

impl Passage<'_> {
    /// Counts the lines from `start` through `end`, including partial ones.
    ///
    /// ```
    /// use repo_reaper_one_indexed::OneIndexed;
    /// use repo_reaper_passages::Passage;
    ///
    /// let content = "fn retry() {\n    connect();\n}\n";
    /// let passage = Passage {
    ///     start: OneIndexed::new(5).unwrap(),
    ///     end: OneIndexed::new(7).unwrap(),
    ///     start_byte: 40,
    ///     end_byte: 40 + content.len(),
    ///     content,
    ///     coverage: 0,
    /// };
    /// assert_eq!(passage.lines(), 3);
    /// ```
    pub fn lines(&self) -> usize {
        self.end.get() - self.start.to_zero_indexed()
    }
}

/// A query prepared for selecting passages from any number of sources.
///
/// Term weights come from the index once, at construction. Sources are passed in
/// as text, so they need not match the indexed version.
///
/// ```
/// use repo_reaper_passages::PassageQuery;
/// # use repo_reaper_query::AnalyzedQuery;
/// # use repo_reaper_tokenizer::{Config, FieldAnalyzer};
///
/// let source = "open();\nretry();\n";
/// # use std::path::PathBuf;
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_reader::IndexMode;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
/// # let index = InvertedIndex::try_from_paths(
/// #     [PathBuf::from("src/net.rs")].into(),
/// #     |_| Ok::<_, std::io::Error>(source.to_owned()),
/// #     &config,
/// #     IndexMode::Ranked,
/// #     None,
/// # )?;
/// let query = AnalyzedQuery::new_code_search("retry", &config);
/// let plan = PassageQuery::new(&index, &query, &config);
///
/// let indexed = plan.select(source, FieldAnalyzer::Code, 1).unwrap();
/// let edited = plan.select("\n\nretry();\n", FieldAnalyzer::Code, 1).unwrap();
/// assert_eq!((indexed.start.get(), edited.start.get()), (2, 3));
/// # Ok::<(), std::io::Error>(())
/// ```
pub struct PassageQuery<'a> {
    terms: QueryTerms<'a>,
    config: &'a Config,
    locations: Vec<Location<'a>>,
    max_focus: usize,
}

fn vocabulary<'a>(items: impl ExactSizeIterator<Item = (&'a str, u16)>) -> QueryTerms<'a> {
    let mut terms = QueryTerms::with_capacity(items.len());
    for (word, weight) in items {
        assert!(
            terms.push(word, weight),
            "ranking exceeded its passage term limit"
        );
    }
    terms
}

impl<'a> PassageQuery<'a> {
    /// Weighs the query's terms by their rarity in `index` and parses any source
    /// locations, such as `src/net.rs:42`, from its original text.
    ///
    /// Terms absent from the index are ignored, even if a source contains them. Pass
    /// the `config` used to build the index and the query, so that terms agree.
    ///
    /// ```
    /// use repo_reaper_passages::PassageQuery;
    /// # use repo_reaper_query::AnalyzedQuery;
    /// # use repo_reaper_tokenizer::{Config, FieldAnalyzer};
    ///
    /// let source = "open();\nretry();\n";
    /// # use std::path::PathBuf;
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_reader::IndexMode;
    /// # use rust_stemmers::{Algorithm, Stemmer};
    /// # let config = Config {
    /// #     n_grams: 1,
    /// #     stemmer: Stemmer::create(Algorithm::English),
    /// #     stop_words: Default::default(),
    /// # };
    /// # let index = InvertedIndex::try_from_paths(
    /// #     [PathBuf::from("src/net.rs")].into(),
    /// #     |_| Ok::<_, std::io::Error>(source.to_owned()),
    /// #     &config,
    /// #     IndexMode::Ranked,
    /// #     None,
    /// # )?;
    /// let query = AnalyzedQuery::new_code_search("retry jitter", &config);
    /// let plan = PassageQuery::new(&index, &query, &config);
    ///
    /// let known = plan.select("retry();\n", FieldAnalyzer::Code, 1).unwrap();
    /// let unknown = plan.select("jitter();\n", FieldAnalyzer::Code, 1).unwrap();
    /// assert!(known.coverage > 0);
    /// assert_eq!(unknown.coverage, 0);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn new(
        index: &impl RankedIndexReader,
        query: &'a AnalyzedQuery,
        config: &'a Config,
    ) -> Self {
        Self {
            terms: vocabulary(passage_terms(index, query)),
            config,
            locations: Location::parse(query.original_text()),
            max_focus: usize::MAX,
        }
    }

    /// Limit the scored region independently of the displayed context.
    ///
    /// The focus window is a third of the displayed lines, rounded up. This caps it at
    /// `lines`, so terms further apart no longer count together. Zero acts as one.
    ///
    /// ```
    /// use repo_reaper_passages::PassageQuery;
    /// # use repo_reaper_query::AnalyzedQuery;
    /// # use repo_reaper_tokenizer::{Config, FieldAnalyzer};
    ///
    /// let source = "retry();\nbackoff();\n\n\n\nclose();\n";
    /// # use std::path::PathBuf;
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_reader::IndexMode;
    /// # use rust_stemmers::{Algorithm, Stemmer};
    /// # let config = Config {
    /// #     n_grams: 1,
    /// #     stemmer: Stemmer::create(Algorithm::English),
    /// #     stop_words: Default::default(),
    /// # };
    /// # let index = InvertedIndex::try_from_paths(
    /// #     [PathBuf::from("src/net.rs")].into(),
    /// #     |_| Ok::<_, std::io::Error>(source.to_owned()),
    /// #     &config,
    /// #     IndexMode::Ranked,
    /// #     None,
    /// # )?;
    /// let query = AnalyzedQuery::new_code_search("retry backoff", &config);
    ///
    /// // Six displayed lines give a two-line focus, which holds both terms.
    /// let wide = PassageQuery::new(&index, &query, &config);
    /// let narrow = PassageQuery::new(&index, &query, &config).with_focus_limit(1);
    /// let both = wide.select(source, FieldAnalyzer::Code, 6).unwrap();
    /// let one = narrow.select(source, FieldAnalyzer::Code, 6).unwrap();
    /// assert_eq!(both.content, one.content);
    /// assert!(both.coverage > one.coverage);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn with_focus_limit(mut self, lines: usize) -> Self {
        self.max_focus = lines.max(1);
        self
    }

    /// Select the earliest maximum. A path-only match falls back to the header.
    ///
    /// Returns at most `lines` lines and [`MAX_BYTES`] bytes. A longer passage is
    /// clipped around its referenced line, or else around its strongest term. When
    /// nothing matches, the passage starts at line 1 and has zero coverage. `None`
    /// means that `source` is empty or `lines` is zero.
    ///
    /// Source locations in the query have no effect here because the path is unknown.
    /// Use [`select_in`](Self::select_in) for those.
    ///
    /// ```
    /// use repo_reaper_passages::PassageQuery;
    /// # use repo_reaper_query::AnalyzedQuery;
    /// # use repo_reaper_tokenizer::{Config, FieldAnalyzer};
    ///
    /// let source = "open();\nretry();\nclose();\nretry();\n";
    /// # use std::path::PathBuf;
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_reader::IndexMode;
    /// # use rust_stemmers::{Algorithm, Stemmer};
    /// # let config = Config {
    /// #     n_grams: 1,
    /// #     stemmer: Stemmer::create(Algorithm::English),
    /// #     stop_words: Default::default(),
    /// # };
    /// # let index = InvertedIndex::try_from_paths(
    /// #     [PathBuf::from("src/net.rs")].into(),
    /// #     |_| Ok::<_, std::io::Error>(source.to_owned()),
    /// #     &config,
    /// #     IndexMode::Ranked,
    /// #     None,
    /// # )?;
    /// let query = AnalyzedQuery::new_code_search("retry", &config);
    /// let plan = PassageQuery::new(&index, &query, &config);
    ///
    /// let first = plan.select(source, FieldAnalyzer::Code, 1).unwrap();
    /// assert_eq!((first.start.get(), first.content), (2, "retry();\n"));
    ///
    /// let header = plan.select("mod net;\nmod disk;\n", FieldAnalyzer::Code, 1).unwrap();
    /// assert_eq!((header.content, header.coverage), ("mod net;\n", 0));
    ///
    /// assert!(plan.select("", FieldAnalyzer::Code, 1).is_none());
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn select<'s>(
        &self,
        source: &'s str,
        analyzer: FieldAnalyzer,
        lines: usize,
    ) -> Option<Passage<'s>> {
        self.select_in(Path::new(""), OneIndexed::MIN, source, analyzer, lines)
    }

    /// Rank a file or a block beginning at `first_line`. Returned positions
    /// are local to the block. A location from the query contributes once
    /// if its path and line fall within this block.
    ///
    /// Paths match when either is a whole-component suffix of the other. An empty
    /// `path` disables locations. Limits, clipping, ties and `None` are as for
    /// [`select`](Self::select).
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_one_indexed::OneIndexed;
    /// use repo_reaper_passages::PassageQuery;
    /// # use repo_reaper_query::AnalyzedQuery;
    /// # use repo_reaper_tokenizer::{Config, FieldAnalyzer};
    ///
    /// // Lines 40 through 42 of a larger file.
    /// let first_line = OneIndexed::new(40).unwrap();
    /// let source = "retry();\nretry();\nclose();\n";
    /// # use std::path::PathBuf;
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_reader::IndexMode;
    /// # use rust_stemmers::{Algorithm, Stemmer};
    /// # let config = Config {
    /// #     n_grams: 1,
    /// #     stemmer: Stemmer::create(Algorithm::English),
    /// #     stop_words: Default::default(),
    /// # };
    /// # let index = InvertedIndex::try_from_paths(
    /// #     [PathBuf::from("src/net.rs")].into(),
    /// #     |_| Ok::<_, std::io::Error>(source.to_owned()),
    /// #     &config,
    /// #     IndexMode::Ranked,
    /// #     None,
    /// # )?;
    /// let query = AnalyzedQuery::new_code_search("retry fails at src/net.rs:42", &config);
    /// let plan = PassageQuery::new(&index, &query, &config);
    /// let select = |path| {
    ///     plan.select_in(Path::new(path), first_line, source, FieldAnalyzer::Code, 1)
    ///         .unwrap()
    /// };
    ///
    /// // The reference outweighs the matching term on local line 1.
    /// let referenced = select("src/net.rs");
    /// assert_eq!((referenced.start.get(), referenced.content), (3, "close();\n"));
    /// assert_eq!(select("src/disk.rs").start, OneIndexed::MIN);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.passage", level = "debug", skip_all, fields(bytes = source.len(), lines)))]
    pub fn select_in<'s>(
        &self,
        path: &Path,
        first_line: OneIndexed,
        source: &'s str,
        analyzer: FieldAnalyzer,
        lines: usize,
    ) -> Option<Passage<'s>> {
        if lines == 0 || source.is_empty() {
            return None;
        }
        let rows = Lines::new(source);
        let count = rows.count;
        let lines = lines.min(count);
        let width = lines.div_ceil(3).min(self.max_focus);
        let locations = || {
            self.locations
                .iter()
                .filter_map(|loc| loc.within(path, first_line, count))
        };
        // Only lines within width - 1 of a reference can share its window.
        // References are sorted, so a single bounded scan is sufficient.
        let mut hints = locations();
        let (from, until) = match hints.next() {
            None => (0, count),
            Some(first) => {
                let last = hints.next_back().unwrap_or(first);
                (
                    first.get().saturating_sub(width),
                    last.get().saturating_add(width - 1).min(count),
                )
            }
        };
        let base = rows.offset(from);
        let region = &source[base..rows.offset(until)];
        let (relative, coverage, mut peak) = self.focus(
            region,
            analyzer,
            width,
            locations().map(|line| {
                line.checked_sub(from)
                    .expect("reference is inside the window")
            }),
        );
        peak.byte += base;
        let best = from + relative;
        let first = display_start(count, lines, best, width);
        let mut start = rows.offset(first);
        let mut end = rows.offset(first + lines);

        let (first_line, last_line) = if end - start > MAX_BYTES {
            // Keep the strongest lexeme in view even on a single minified line.
            let focus = best..best + width;
            let location = locations().find(|line| focus.contains(&line.to_zero_indexed()));
            let span = location.map_or(focus, |line| line.to_zero_indexed()..line.get());
            let center = rows.offset(span.start);
            let core = center..rows.offset(span.end);
            let anchor = if peak.weight == 0 {
                center
            } else if core.contains(&peak.byte) {
                peak.byte
            } else {
                center + self.strongest(&source[core], analyzer, peak.weight)
            };
            start = anchor
                .saturating_sub(MAX_BYTES / 2)
                .clamp(start, end - MAX_BYTES);
            end = source.floor_char_boundary(start + MAX_BYTES);
            start = source.ceil_char_boundary(start);
            (rows.number(start), rows.number(end - 1))
        } else {
            let first_line = OneIndexed::from_zero_indexed(first);
            (first_line, first_line.checked_add(lines - 1)?)
        };
        Some(Passage {
            start: first_line,
            end: last_line,
            start_byte: start,
            end_byte: end,
            content: &source[start..end],
            coverage,
        })
    }

    /// Merge lexical matches and explicit references in source order. A
    /// complete window cannot lose a tie to a later occurrence.
    fn focus(
        &self,
        region: &str,
        analyzer: FieldAnalyzer,
        width: usize,
        references: impl Iterator<Item = OneIndexed>,
    ) -> (usize, i32, Peak) {
        let mut windows = Windows::new(width);
        let mut references = references.peekable();
        let ceiling = self.terms.total()
            + if references.peek().is_some() {
                LOCATION_WEIGHT
            } else {
                0
            };
        let mut record_locations = |through: OneIndexed, windows: &mut Windows| {
            while let Some(at) = references.next_if(|&n| n <= through) {
                windows.record(at, MAX_PASSAGE_TERMS, LOCATION_WEIGHT);
            }
        };
        let mut line = OneIndexed::MIN;
        let mut cursor = 0;
        let mut peak = Peak::default();
        let mut observe = |byte, term: &str| {
            if let Some((id, weight)) = self.terms.get(term) {
                line = advance_line(region.as_bytes(), cursor, byte, line);
                cursor = byte;
                record_locations(line, &mut windows);
                windows.record(line, id, i32::from(weight));
                peak.observe(byte, weight);
                if windows.best().1 == ceiling {
                    return ControlFlow::Break(());
                }
            }
            ControlFlow::Continue(())
        };
        if self.terms.total() == 0
            || analyzer
                .try_for_each_occurrence(region, self.config, &mut observe)
                .is_continue()
        {
            record_locations(OneIndexed::MAX, &mut windows);
        }
        let (start, coverage) = windows.best();
        (start, coverage, peak)
    }

    /// The earliest overall maximum was outside the selected region.
    /// Search just that region, stopping at the first equal weight.
    fn strongest(&self, core: &str, analyzer: FieldAnalyzer, limit: u16) -> usize {
        let mut peak = Peak::default();
        let _ = analyzer.try_for_each_occurrence(core, self.config, |byte, term| {
            if let Some((_, weight)) = self.terms.get(term) {
                peak.observe(byte, weight);
                if weight == limit {
                    return ControlFlow::Break(());
                }
            }
            ControlFlow::Continue(())
        });
        peak.byte
    }
}

#[derive(Default)]
struct Peak {
    byte: usize,
    weight: u16,
}

impl Peak {
    #[inline]
    fn observe(&mut self, byte: usize, weight: u16) {
        if weight > self.weight {
            self.byte = byte;
            self.weight = weight;
        }
    }
}

// Each term contributes at most once.
// A location outranks the combined lexical evidence. Multiple references
// to one focus window earn the same credit as a single reference.
const LOCATION_WEIGHT: i32 = (MAX_PASSAGE_TERMS * (u16::MAX as usize) + 1) as i32;
const _: () = assert!(2 * MAX_PASSAGE_TERMS * (u16::MAX as usize) < i32::MAX as usize);

#[cfg(test)]
mod tests;
