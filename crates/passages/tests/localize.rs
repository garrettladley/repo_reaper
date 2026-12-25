//! Compare the whole localizer with a direct search over original source lines.
use hegel::{Hegel, Settings, TestCase, generators as gs};
use repo_reaper_index::InvertedIndex;
use repo_reaper_passages::PassageQuery;
use repo_reaper_query::AnalyzedQuery;
use repo_reaper_tokenizer::{Config, FieldAnalyzer};
use rust_stemmers::{Algorithm, Stemmer};

#[test]
fn generated_files() {
    let config = Config {
        n_grams: 1,
        stemmer: Stemmer::create(Algorithm::English),
        stop_words: Default::default(),
    };
    let index = InvertedIndex::from_documents(&[("x", &[("alpha", 1), ("beta", 1), ("gamma", 1)])]);
    let query = AnalyzedQuery::new_code_search("alpha beta gamma", &config);
    let mut settings = Settings::new()
        .database(Some(
            concat!(env!("CARGO_TARGET_TMPDIR"), "/hegel").to_owned(),
        ))
        .database_key("passages");
    if std::env::var_os("HEGEL_TEST_CASES").is_none() {
        settings = settings.test_cases(512);
    }
    Hegel::new(move |tc: TestCase| {
        let masks = tc.draw(
            gs::vecs(gs::integers::<u8>().max_value(7))
                .min_size(1)
                .max_size(80),
        );
        let count = masks.len();
        let lines = tc.draw(gs::integers::<usize>().min_value(1).max_value(count + 3));
        let text: String = masks
            .iter()
            .enumerate()
            .map(|(i, mask)| {
                let mut row = String::from("λ");
                if mask & 1 > 0 {
                    row.push_str(" AlphaAlpha alpha");
                }
                if mask & 2 > 0 {
                    row.push_str(" foo_beta");
                }
                if mask & 4 > 0 {
                    row.push_str(" gamma");
                }
                row.push_str(if i % 2 == 0 { "\n" } else { "\r\n" });
                row
            })
            .collect();
        let plan = PassageQuery::new(&index, &query, &config);
        let got = plan.select(&text, FieldAnalyzer::Code, lines).unwrap();
        let displayed = lines.min(count);
        let width = displayed.div_ceil(3);
        let (_, std::cmp::Reverse(best)) = masks
            .windows(width)
            .enumerate()
            .map(|(i, win)| {
                (
                    win.iter().fold(0u8, |a, &b| a | b).count_ones(),
                    std::cmp::Reverse(i),
                )
            })
            .max()
            .unwrap();
        // Enumerate all legal displays, then minimize the distance to the
        // intended position without using the production clamping formula.
        let first = (0..=count - displayed)
            .filter(|&i| i <= best && best + width <= i + displayed)
            .min_by_key(|&i| (best + width / 2).abs_diff(i + displayed / 4))
            .unwrap();
        assert_eq!(
            (got.start.get(), got.end.get()),
            (first + 1, first + displayed)
        );
        assert_eq!(
            got.content,
            text.split_inclusive('\n')
                .skip(first)
                .take(displayed)
                .collect::<String>()
        );
    })
    .settings(settings)
    .run();
}
