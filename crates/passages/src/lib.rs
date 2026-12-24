//! Localize ranked files without storing their source in the index.
//!
//! Each distinct query term earns its weight once in a central window. The
//! display budget adds context on both sides, with extra room at file edges.

use std::collections::HashMap;

use repo_reaper_index::RankedIndexReader;
use repo_reaper_query::AnalyzedQuery;
use repo_reaper_ranking::{MAX_PASSAGE_TERMS, passage_terms};
use repo_reaper_search_kernel::{best_prefix, new_coverage_start};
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
    /// Weighted distinct-term score of the central window before byte clipping.
    pub coverage: i32,
}

pub struct PassageQuery<'a> {
    terms: HashMap<&'a str, (usize, u16)>,
    config: &'a Config,
}

impl<'a> PassageQuery<'a> {
    pub fn new(
        index: &impl RankedIndexReader,
        query: &'a AnalyzedQuery,
        config: &'a Config,
    ) -> Self {
        let terms = passage_terms(index, query)
            .enumerate()
            .map(|(id, (word, weight))| (word, (id, weight)))
            .collect();
        Self { terms, config }
    }

    /// Select the earliest maximum. A path-only match falls back to the header.
    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.passage", level = "debug", skip_all, fields(bytes = source.len(), lines)))]
    pub fn select<'s>(
        &self,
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
        let width = lines.div_ceil(2);
        let mut windows = Windows::new(count, width);
        let mut line = 1;
        analyzer.for_each_occurrence(source, self.config, |byte, term| {
            if let Some(&(id, weight)) = self.terms.get(term) {
                while byte >= boundaries[line] {
                    line += 1;
                }
                windows.record(line, id, weight);
            }
        });
        let (best, coverage) = windows.best();
        let first = best.saturating_sub((lines - width) / 2).min(count - lines);
        let mut start = boundaries[first];
        let mut end = boundaries[first + lines];

        if end - start > MAX_BYTES {
            // Keep the strongest lexeme in view even on a single minified line.
            let center = boundaries[best];
            let mut anchor = center;
            let mut peak = 0;
            let core = &source[center..boundaries[best + width]];
            analyzer.for_each_occurrence(core, self.config, |offset, term| {
                if let Some(&(_, weight)) = self.terms.get(term)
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
const _: () = assert!(MAX_PASSAGE_TERMS * (u16::MAX as usize) <= i32::MAX as usize);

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
        let start = new_coverage_start(previous, end, self.width);
        self.delta[start] += i32::from(weight);
        self.delta[end] -= i32::from(weight);
        self.previous[id] = end;
    }

    fn best(&self) -> (usize, i32) {
        let candidates = &self.delta[..self.delta.len() - self.width];
        let start = best_prefix(candidates);
        (start, candidates[..=start].iter().sum())
    }
}

#[cfg(test)]
mod tests;
