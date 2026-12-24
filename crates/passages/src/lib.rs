//! Localize ranked files without storing their source in the index.
//!
//! Each distinct query term earns its weight once in a focus window. The
//! display budget favors following context, such as a declaration's body.

use std::{collections::HashMap, path::Path};

mod locations;
use locations::Location;
use repo_reaper_index::RankedIndexReader;
use repo_reaper_query::AnalyzedQuery;
use repo_reaper_ranking::{MAX_PASSAGE_TERMS, passage_terms};
pub use repo_reaper_search_kernel::context_share;
use repo_reaper_search_kernel::{TermMask, best_prefix, display_start, new_coverage_start};
use repo_reaper_tokenizer::{Config, FieldAnalyzer};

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

pub struct PassageQuery<'a> {
    mask: TermMask,
    terms: HashMap<&'a str, (usize, u16)>,
    config: &'a Config,
    locations: Vec<Location<'a>>,
    max_focus: usize,
}

impl<'a> PassageQuery<'a> {
    pub fn new(
        index: &impl RankedIndexReader,
        query: &'a AnalyzedQuery,
        config: &'a Config,
    ) -> Self {
        let terms: HashMap<_, _> = passage_terms(index, query)
            .enumerate()
            .map(|(id, (word, weight))| (word, (id, weight)))
            .collect();
        Self {
            mask: terms.keys().copied().collect(),
            terms,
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
        let mut boundaries = vec![0];
        for (byte, _) in source.match_indices('\n') {
            boundaries.push(byte + 1);
        }
        if boundaries.last() != Some(&source.len()) {
            boundaries.push(source.len());
        }

        let count = boundaries.len() - 1;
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
        let mut windows = Windows::new(until - from, width);
        let mut previous = 0;
        for line in locations() {
            let end = line - from;
            if previous != end {
                windows.cover(previous, end, LOCATION_WEIGHT);
                previous = end;
            }
        }

        let mut line = from + 1;
        let base = boundaries[from];
        let region = &source[base..boundaries[until]];
        analyzer.for_each_occurrence(region, self.config, |byte, term| {
            if self.mask.may_contain(term.as_bytes())
                && let Some(&(id, weight)) = self.terms.get(term)
            {
                while base + byte >= boundaries[line] {
                    line += 1;
                }
                windows.record(line - from, id, weight);
            }
        });
        let (relative, coverage) = windows.best();
        let best = from + relative;
        let first = display_start(count, lines, best, width);
        let mut start = boundaries[first];
        let mut end = boundaries[first + lines];

        if end - start > MAX_BYTES {
            // Keep the strongest lexeme in view even on a single minified line.
            let location = locations().find(|&line| best < line && line <= best + width);
            let (left, right) = location.map_or((best, best + width), |line| (line - 1, line));
            let center = boundaries[left];
            let mut anchor = center;
            let mut peak = 0;
            let core = &source[center..boundaries[right]];
            analyzer.for_each_occurrence(core, self.config, |offset, term| {
                if self.mask.may_contain(term.as_bytes())
                    && let Some(&(_, weight)) = self.terms.get(term)
                    && weight > peak
                {
                    anchor = center + offset;
                    peak = weight;
                }
            });
            start = anchor
                .saturating_sub(MAX_BYTES / 2)
                .clamp(start, end - MAX_BYTES);
            end = source.floor_char_boundary(start + MAX_BYTES);
            start = source.ceil_char_boundary(start);
        }
        Some(Passage {
            start: boundaries.partition_point(|&offset| offset <= start),
            end: boundaries.partition_point(|&offset| offset < end),
            start_byte: start,
            end_byte: end,
            content: &source[start..end],
            coverage,
        })
    }
}

// Each term can add or subtract its weight at most once per boundary.
// A location outranks the combined lexical evidence. Multiple references
// to one focus window earn the same credit as a single reference.
const LOCATION_WEIGHT: i32 = (MAX_PASSAGE_TERMS * (u16::MAX as usize) + 1) as i32;
const _: () = assert!(2 * MAX_PASSAGE_TERMS * (u16::MAX as usize) < i32::MAX as usize);

struct Windows {
    previous: [usize; MAX_PASSAGE_TERMS],
    delta: Vec<i32>,
    width: usize,
}

impl Windows {
    fn new(count: usize, width: usize) -> Self {
        Self {
            previous: [0; MAX_PASSAGE_TERMS],
            delta: vec![0; count + 1],
            width,
        }
    }

    #[inline]
    fn record(&mut self, end: usize, id: usize, weight: u16) {
        let previous = self.previous[id];
        if previous == end {
            return;
        }
        self.cover(previous, end, i32::from(weight));
        self.previous[id] = end;
    }

    #[inline]
    fn cover(&mut self, previous: usize, end: usize, weight: i32) {
        let start = new_coverage_start(previous, end, self.width);
        self.delta[start] += weight;
        self.delta[end] -= weight;
    }

    fn best(&self) -> (usize, i32) {
        let candidates = &self.delta[..self.delta.len() - self.width];
        let start = best_prefix(candidates);
        (start, candidates[..=start].iter().sum())
    }
}

#[cfg(test)]
mod tests;
