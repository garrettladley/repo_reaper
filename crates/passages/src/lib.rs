//! Localize ranked files without storing their source in the index.
//!
//! Each distinct query term earns its weight once in a focus window. The
//! display budget favors following context, such as a declaration's body.

use std::{ops::ControlFlow, path::Path};

mod lines;
mod locations;
mod windows;
use lines::Lines;
use locations::Location;
use repo_reaper_query::AnalyzedQuery;
use repo_reaper_ranking::{MAX_PASSAGE_TERMS, passage_terms};
use repo_reaper_reader::RankedIndexReader;
pub use repo_reaper_search_kernel::LineBudget;
use repo_reaper_search_kernel::{QueryTerms, display_start};
use repo_reaper_text_kernel::advance_line;
use repo_reaper_tokenizer::{Config, FieldAnalyzer};
use windows::Windows;

pub const DEFAULT_LINES: usize = 21;
pub const MAX_BYTES: usize = 4096;

/// One contiguous slice. Lines are 1-based and inclusive. Byte offsets are
/// 0-based with an exclusive end. CRLF and final newlines are preserved.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Passage<'s> {
    pub start: usize,
    pub end: usize,
    pub start_byte: usize,
    pub end_byte: usize,
    pub content: &'s str,
    /// Distinct term and source-location evidence before byte clipping.
    pub coverage: i32,
}

impl Passage<'_> {
    pub fn lines(&self) -> usize {
        self.end - self.start + 1
    }
}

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
    pub fn with_focus_limit(mut self, lines: usize) -> Self {
        self.max_focus = lines.max(1);
        self
    }

    /// Select the earliest maximum. A path-only match falls back to the header.
    pub fn select<'s>(
        &self,
        source: &'s str,
        analyzer: FieldAnalyzer,
        lines: usize,
    ) -> Option<Passage<'s>> {
        self.select_in(Path::new(""), 1, source, analyzer, lines)
    }

    /// Rank a file or a block beginning at one-based `first_line`. Returned
    /// positions are local to the block. A location from the query contributes
    /// once if its path and line fall within this block.
    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.passage", level = "debug", skip_all, fields(bytes = source.len(), lines)))]
    pub fn select_in<'s>(
        &self,
        path: &Path,
        first_line: usize,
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
                    first.saturating_sub(width),
                    last.saturating_add(width - 1).min(count),
                )
            }
        };
        let base = rows.offset(from);
        let region = &source[base..rows.offset(until)];
        let (relative, coverage, mut peak) =
            self.focus(region, analyzer, width, locations().map(|n| n - from));
        peak.byte += base;
        let best = from + relative;
        let first = display_start(count, lines, best, width);
        let mut start = rows.offset(first);
        let mut end = rows.offset(first + lines);

        let (first_line, last_line) = if end - start > MAX_BYTES {
            // Keep the strongest lexeme in view even on a single minified line.
            let location = locations().find(|&line| best < line && line <= best + width);
            let (left, right) = location.map_or((best, best + width), |line| (line - 1, line));
            let center = rows.offset(left);
            let core = center..rows.offset(right);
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
            (first + 1, first + lines)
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
        references: impl Iterator<Item = usize>,
    ) -> (usize, i32, Peak) {
        let mut windows = Windows::new(width);
        let mut references = references.peekable();
        let ceiling = self.terms.total()
            + if references.peek().is_some() {
                LOCATION_WEIGHT
            } else {
                0
            };
        let mut record_locations = |through: usize, windows: &mut Windows| {
            while let Some(at) = references.next_if(|&n| n <= through) {
                windows.record(at, MAX_PASSAGE_TERMS, LOCATION_WEIGHT);
            }
        };
        let mut line = 1;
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
            record_locations(usize::MAX, &mut windows);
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
