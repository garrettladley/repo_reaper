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
        terms: vocabulary([("alpha", 1), ("beta", 3), ("quasar", 4)].into_iter()),
        config,
        locations: Vec::new(),
        max_focus: usize::MAX,
    }
}

#[test]
fn capping_the_scored_region_keeps_the_display_budget() {
    let cfg = config();
    let source = "alpha\nbeta\nquasar\n\n\n\n\n\n\n";
    for (limit, expected) in [(0, 4), (1, 4), (2, 7), (3, 8), (usize::MAX, 8)] {
        let excerpt = plan(&cfg)
            .with_focus_limit(limit)
            .select(source, FieldAnalyzer::Code, 9)
            .unwrap();
        assert_eq!(excerpt.coverage, expected);
        assert_eq!(excerpt.content, source);
    }
}

#[test]
fn respects_edges_line_endings_and_compounds() {
    let cfg = config();
    let q = plan(&cfg);
    let source = "alpha alpha\r\nπ\n\r\nfooBeta\r\nquasar";
    let best = q.select(source, FieldAnalyzer::Code, 3).unwrap();
    assert_eq!((best.start.get(), best.end.get(), best.coverage), (3, 5, 4));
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
    assert_eq!((best.start.get(), best.end.get(), best.coverage), (2, 2, 4));
    assert!(best.content.len() <= MAX_BYTES);
    assert!(best.content.contains("quasar"));
    assert_eq!(best.content, &source[best.start_byte..best.end_byte]);
}

#[test]
fn last_newline_does_not_create_an_empty_line() {
    let cfg = config();
    let q = plan(&cfg);
    let best = q.select("other\n\n", FieldAnalyzer::Code, 5).unwrap();
    assert_eq!((best.start.get(), best.end.get(), best.coverage), (1, 2, 0));
    assert_eq!(best.content, "other\n\n");
}

#[test]
fn maximum_weights_do_not_overflow() {
    let mut windows = Windows::new(2);
    for line in (0..100).map(OneIndexed::from_zero_indexed) {
        for id in 0..MAX_PASSAGE_TERMS {
            windows.record(line, id, i32::from(u16::MAX));
            windows.record(line, id, i32::from(u16::MAX));
        }
    }
    assert_eq!(
        windows.best(),
        (0, MAX_PASSAGE_TERMS as i32 * i32::from(u16::MAX))
    );
}

#[test]
fn renewing_live_terms_agrees_with_independent_prefix_sums() {
    use repo_reaper_search_kernel::{best_prefix, new_coverage_start};

    let count = 5_000;
    for width in [1, 7, 127, 1024, count] {
        let mut windows = Windows::new(width);
        let mut previous = [0; MAX_PASSAGE_TERMS + 1];
        let mut deltas = vec![0; count + 1];
        for end in 1..=count {
            if (1_500..3_000).contains(&end) {
                continue;
            }
            for id in [end % 3, end % MAX_PASSAGE_TERMS, MAX_PASSAGE_TERMS] {
                let weight = if id == MAX_PASSAGE_TERMS {
                    LOCATION_WEIGHT
                } else {
                    (id + 1) as i32
                };
                let start = new_coverage_start(previous[id], end, width);
                deltas[start] += weight;
                deltas[end] -= weight;
                previous[id] = end;
                windows.record(OneIndexed::new(end).unwrap(), id, weight);
            }
        }
        let best = best_prefix(&deltas[..=count - width]);
        assert_eq!(windows.best(), (best, deltas[..=best].iter().sum()));
    }
}

quickcheck::quickcheck! {
    fn matches_exhaustive_distinct_coverage(lines: Vec<u8>, w: usize) -> bool {
        let mut lines = lines;
        lines.push(0);
        let width = w % lines.len() + 1;
        let mut windows = Windows::new(width);
        for (i, &mask) in lines.iter().enumerate() {
            let line = OneIndexed::from_zero_indexed(i);
            for id in 0..8 {
                if mask & (1 << id) != 0 {
                    windows.record(line, id, 1 << id);
                    windows.record(line, id, 1 << id);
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
        best.content.len() <= MAX_BYTES && best.lines() <= width &&
            best.content == &source[best.start_byte..best.end_byte] &&
            best.start.get() == line(best.start_byte) && best.end.get() == line(best.end_byte - 1)
    }
}

#[test]
fn explicit_locations_stay_within_their_file_and_block() {
    let cfg = config();
    let source = "quasar\nalpha\nother\n";
    let mut q = plan(&cfg);
    for hint in [
        "src/module.rb:43:7",
        "/work/src/module.rb#L43-L48",
        "at module.rb(43,2)",
        r#"File "C:\source tree\src\module.rb", line 43, in call"#,
        "File 'src/module.rb', line 43",
    ] {
        q.locations = Location::parse(hint);
        let select = |path: &str, first| {
            let first = OneIndexed::new(first).unwrap();
            q.select_in(Path::new(path), first, source, FieldAnalyzer::Code, 1)
                .unwrap()
        };
        let picked = select("src/module.rb", 41);
        assert_eq!(
            (picked.start.get(), picked.end.get(), picked.content),
            (3, 3, "other\n"),
            "{hint}"
        );
        assert_eq!(select("src/notmodule.rb", 41).start, OneIndexed::MIN);
        assert_eq!(select("src/module.rb", 1).start, OneIndexed::MIN);
        assert_eq!(select("src/module.rb", 44).start, OneIndexed::MIN);
        assert_eq!(
            q.select(source, FieldAnalyzer::Code, 1).unwrap().start,
            OneIndexed::MIN
        );
    }
}

#[test]
fn a_dotfile_reference_targets_just_that_basename() {
    let hints = Location::parse(".env:42 and .settings/ci.設定#L24");
    assert_eq!(hints.len(), 2);
    assert_eq!(
        hints[0].within(
            Path::new(".settings/ci.設定"),
            OneIndexed::new(20).unwrap(),
            5
        ),
        OneIndexed::new(5)
    );
    let first = OneIndexed::new(41).unwrap();
    assert_eq!(
        hints[1].within(Path::new("src/.env"), first, 2),
        OneIndexed::new(2)
    );
    assert_eq!(hints[1].within(Path::new("src/local.env"), first, 2), None);
}

#[test]
fn malformed_and_unrelated_text_cannot_create_an_anchor() {
    let malformed = "2025.10.1:17 3:30 line 123 file.rs:0 file.go:-1 fn(15) main.cpp:12345678901 log.js:4x file.c#L";
    assert!(Location::parse(malformed).is_empty());
    assert!(Location::parse("file.rs:4294967296").is_empty());
    let huge = "a".repeat(2048) + ".js:23";
    assert!(Location::parse(&huge).is_empty());
    let q = Location::parse("one/src/a.rb:17");
    assert!(
        q[0].within(Path::new("other/src/a.rb"), OneIndexed::MIN, 30)
            .is_none()
    );
}

#[test]
fn repeated_references_count_once_and_coverage_breaks_ties() {
    let cfg = config();
    let mut q = plan(&cfg);
    q.locations = Location::parse("x.c:3 x.c:1 x.c:1");
    let p = q
        .select_in(
            Path::new("x.c"),
            OneIndexed::MIN,
            "alpha\nbeta\nquasar\n",
            FieldAnalyzer::Code,
            1,
        )
        .unwrap();
    assert_eq!((p.start.get(), p.coverage), (3, LOCATION_WEIGHT + 4));
}

#[test]
fn byte_clip_keeps_the_referenced_line_in_view() {
    let cfg = config();
    let mut q = plan(&cfg);
    q.locations = Location::parse("x.c:2");
    let source = "quasar".repeat(3000) + "\nδ\n" + &"other".repeat(2000);
    let p = q
        .select_in(
            Path::new("x.c"),
            OneIndexed::MIN,
            &source,
            FieldAnalyzer::Code,
            3,
        )
        .unwrap();
    assert!(p.content.contains('δ'));
    assert!(p.content.len() <= MAX_BYTES);
    assert_eq!(p.content, &source[p.start_byte..p.end_byte]);
}

quickcheck::quickcheck! {
    fn anchored_search_matches_all_windows(masks:Vec<u8>, limit:u8) -> bool {
        let mut masks = masks;
        masks.push(8);
        masks.truncate(100);
        let cfg=config();
        let lines=(usize::from(limit)+1).min(masks.len());
        let width=lines.div_ceil(3);
        let mut source=String::new();
        let mut text=String::new();
        for (i, &m) in masks.iter().enumerate() {
            for (bit,word) in [(1,"alpha "), (2,"beta "), (4,"quasar ")] {
                if m & bit != 0 {
                    source.push_str(word);
                }
            }
            source.push('\n');
            if m & 8 != 0 {
                text.push_str(&format!(" x.c:{}",i+1));
            }
        }
        let mut q=plan(&cfg);
        q.locations=Location::parse(&text);
        let p=q.select_in(Path::new("x.c"),OneIndexed::MIN,&source,FieldAnalyzer::Code,lines).unwrap();
        let (score, std::cmp::Reverse(best))=masks.windows(width).enumerate().map(|(first,window)|{
            let union=window.iter().fold(0u8,|a,b|a|b);
            let score=[1,3,4,LOCATION_WEIGHT].into_iter().enumerate().filter(|(i,_)|union & (1<<i) !=0).map(|(_,v)|v).sum::<i32>();
            (score,std::cmp::Reverse(first))
        }).max().unwrap();
        let center=best+width/2;
        let expected=center.saturating_sub(lines/4).min(best).min(masks.len()-lines);
        p.coverage == score && p.start.to_zero_indexed() == expected
    }
}
