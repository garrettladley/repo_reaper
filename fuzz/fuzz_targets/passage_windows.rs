#![no_main]

//! Compare streaming selection with exhaustive legal windows on source
//! whose line evidence is known independently of the tokenizer.

use std::{cmp::Reverse, path::Path, sync::OnceLock};

use libfuzzer_sys::fuzz_target;
use repo_reaper_index::InvertedIndex;
use repo_reaper_one_indexed::OneIndexed;
use repo_reaper_passages::{MAX_BYTES, PassageQuery};
use repo_reaper_query::AnalyzedQuery;
use repo_reaper_tokenizer::{Config, FieldAnalyzer};
use rust_stemmers::{Algorithm, Stemmer};

fuzz_target!(|input: &[u8]| {
    let &[budget, cap, reference, pad, ref raw @ ..] = input else {
        return;
    };
    if raw.is_empty() || raw.len() > 128 {
        return;
    }
    static FIXTURE: OnceLock<(Config, InvertedIndex)> = OnceLock::new();
    let (config, index) = FIXTURE.get_or_init(|| {
        let config = Config {
            n_grams: 1,
            stemmer: Stemmer::create(Algorithm::English),
            stop_words: Default::default(),
        };
        // The three equal-weight terms collide in the query table.
        let index =
            InvertedIndex::from_documents(&[("x", &[("alpha", 1), ("atlas", 1), ("axial", 1)])]);
        (config, index)
    });
    let count = raw.len();
    let lines = (usize::from(budget) + 1).min(count);
    let limit = usize::from(cap) + 1;
    let hint = (reference != 0).then(|| (usize::from(reference) - 1) % count);
    let mut query = String::from("alpha atlas axial");
    if let Some(line) = hint {
        query.push_str(&format!("\nsrc/test.code:{}", line + 1));
    }
    let q = AnalyzedQuery::new_code_search(&query, config);
    let plan = PassageQuery::new(index, &q, config).with_focus_limit(limit);
    let mut text = String::new();
    let mut offsets = vec![0];
    let mut matches = Vec::new();
    for (i, &mask) in raw.iter().enumerate() {
        text.push_str("λ ");
        if pad >= 224 && i == usize::from(pad) % count {
            text.push_str(&"紙".repeat(1667));
            text.push(' ');
        }
        matches.push((mask & 7 != 0).then_some(text.len()));
        if mask & 1 != 0 {
            text.push_str("Alpha alpha ");
        }
        if mask & 2 != 0 {
            text.push_str("readAtlas ");
        }
        if mask & 4 != 0 {
            text.push_str("get_axial ");
        }
        if i + 1 < count || mask & 16 == 0 {
            text.push_str(if mask & 8 != 0 { "\r\n" } else { "\n" });
        }
        offsets.push(text.len());
    }
    let actual = plan
        .select_in(
            Path::new("src/test.code"),
            OneIndexed::MIN,
            &text,
            FieldAnalyzer::Code,
            lines,
        )
        .unwrap();

    let width = lines.div_ceil(3).min(limit);
    let (best, _) = raw
        .windows(width)
        .enumerate()
        .filter(|(s, _)| hint.is_none_or(|line| (*s..*s + width).contains(&line)))
        .max_by_key(|(s, win)| {
            (
                (win.iter().fold(0, |m, v| m | v) & 7).count_ones(),
                Reverse(*s),
            )
        })
        .unwrap();
    let first = (0..=count - lines)
        .filter(|&i| i <= best && best + width <= i + lines)
        .min_by_key(|&i| (best + width / 2).abs_diff(i + lines / 4))
        .unwrap();
    let (mut a, mut b) = (offsets[first], offsets[first + lines]);
    if b - a > MAX_BYTES {
        let core = hint.map_or(best..best + width, |i| i..i + 1);
        let start = offsets[core.start];
        let peak = matches[core]
            .iter()
            .flatten()
            .next()
            .copied()
            .unwrap_or(start);
        a = peak.saturating_sub(MAX_BYTES / 2).max(a).min(b - MAX_BYTES);
        b = a + MAX_BYTES;
        while !text.is_char_boundary(a) {
            a += 1;
        }
        while !text.is_char_boundary(b) {
            b -= 1;
        }
    }
    let line = |p: usize| 1 + text.as_bytes()[..p].iter().filter(|&&c| c == b'\n').count();
    assert_eq!((actual.start_byte, actual.end_byte), (a, b));
    assert_eq!(
        (actual.start.get(), actual.end.get()),
        (line(a), line(b - 1))
    );
    assert_eq!(actual.content, &text[a..b]);
});
