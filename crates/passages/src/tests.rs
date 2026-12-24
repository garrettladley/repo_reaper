use rust_stemmers::{Algorithm, Stemmer};

use super::*;

fn config() -> Config {
    Config {
        n_grams: 1,
        stop_words: Default::default(),
        stemmer: Stemmer::create(Algorithm::English),
    }
}

fn plan(config: &Config) -> PassageQuery<'_> {
    PassageQuery {
        terms: HashMap::from([("alpha", (0, 1)), ("beta", (1, 3)), ("quasar", (2, 4))]),
        config,
    }
}

#[test]
fn respects_edges_line_endings_and_compounds() {
    let cfg = config();
    let q = plan(&cfg);
    let source = "alpha alpha\r\nπ\n\r\nfooBeta\r\nquasar";
    let best = q.select(source, FieldAnalyzer::Code, 3).unwrap();
    assert_eq!((best.start, best.end, best.coverage), (3, 5, 4));
    assert_eq!(best.content, "\r\nfooBeta\r\nquasar");
    assert_eq!(best.content, &source[best.start_byte..best.end_byte]);
    assert_eq!(
        q.select(source, FieldAnalyzer::Code, usize::MAX)
            .unwrap()
            .content,
        source
    );
    assert!(q.select("", FieldAnalyzer::Code, 2).is_none());
    assert!(q.select(source, FieldAnalyzer::Code, 0).is_none());
}

#[test]
fn centers_long_utf8_lines_on_evidence() {
    let cfg = config();
    let q = plan(&cfg);
    let padding = "🍕β".repeat(900);
    let source = format!("alpha\n{padding} quasar {padding}\n\n");
    let best = q.select(&source, FieldAnalyzer::Code, 3).unwrap();
    assert_eq!((best.start, best.end, best.coverage), (2, 2, 4));
    assert!(best.content.len() <= MAX_BYTES);
    assert!(best.content.contains("quasar"));
    assert_eq!(best.content, &source[best.start_byte..best.end_byte]);
}

#[test]
fn last_newline_does_not_create_an_empty_line() {
    let cfg = config();
    let q = plan(&cfg);
    let best = q.select("other\n\n", FieldAnalyzer::Code, 5).unwrap();
    assert_eq!((best.start, best.end, best.coverage), (1, 2, 0));
    assert_eq!(best.content, "other\n\n");
}

#[test]
fn maximum_weights_do_not_overflow() {
    let mut windows = Windows::new(101, 2);
    for end in 1..=100 {
        for id in 0..MAX_PASSAGE_TERMS {
            windows.record(end, id, u16::MAX);
            windows.record(end, id, u16::MAX);
        }
    }
    assert_eq!(
        windows.best(),
        (0, MAX_PASSAGE_TERMS as i32 * i32::from(u16::MAX))
    );
}

quickcheck::quickcheck! {
    fn matches_exhaustive_distinct_coverage(lines: Vec<u8>, w: usize) -> bool {
        let mut lines = lines;
        lines.push(0);
        let width = w % lines.len() + 1;
        let mut windows = Windows::new(lines.len(), width);
        for (i, &mask) in lines.iter().enumerate() {
            for id in 0..8 {
                if mask & (1 << id) != 0 {
                    windows.record(i + 1, id, 1 << id);
                    windows.record(i + 1, id, 1 << id);
                }
            }
        }
        // With distinct powers of two as weights, set union is exactly bitwise OR.
        let (score, std::cmp::Reverse(first)) = lines.windows(width).enumerate()
            .map(|(i, slice)| (slice.iter().fold(0, |a, b| a | b), std::cmp::Reverse(i)))
            .max().unwrap();
        windows.best() == (first, i32::from(score))
    }

    fn exact_ranges_even_with_multibyte_and_empty_lines(input: String, w: usize) -> bool {
        let cfg = config();
        let source = input.replace(' ', "\n") + "\nalpha\r\n";
        let width = w.max(1);
        let best = plan(&cfg).select(&source, FieldAnalyzer::Code, width).unwrap();
        let line = |offset: usize| 1 + source.as_bytes()[..offset].iter().filter(|&&b| b == b'\n').count();
        best.content.len() <= MAX_BYTES && best.end - best.start < width &&
            best.content == &source[best.start_byte..best.end_byte] &&
            best.start == line(best.start_byte) && best.end == line(best.end_byte - 1)
    }
}
