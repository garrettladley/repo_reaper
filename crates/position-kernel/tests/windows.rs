//! Differential tests against exhaustive interval enumeration.

use hegel::{Hegel, Settings, TestCase, generators as gs};
use repo_reaper_position_kernel::{Cursor, PositionList, minimum_span, phrase_and_span};

fn check(mut lists: Vec<Vec<u32>>) {
    for row in &mut lists {
        row.sort_unstable();
    }
    let encoded = lists
        .iter()
        .map(|row| PositionList::from_positions(row).unwrap())
        .collect::<Vec<_>>();
    let mut cursors: Vec<_> = encoded.iter().map(Cursor::new).collect();
    let expected = lists
        .iter()
        .flatten()
        .flat_map(|&lo| {
            lists
                .iter()
                .flatten()
                .filter_map(move |&hi| hi.checked_sub(lo).map(|width| (lo, hi, width)))
        })
        .filter(|(lo, hi, _)| {
            lists
                .iter()
                .all(|row| row.iter().any(|p| (lo..=hi).contains(&p)))
        })
        .map(|(_, _, width)| width)
        .min();
    if let [left, right] = &cursors[..] {
        let hits = lists[0]
            .iter()
            .filter(|p| {
                p.checked_add(1)
                    .is_some_and(|next| lists[1].contains(&next))
            })
            .count();
        assert_eq!(phrase_and_span(*left, *right), (hits, expected.unwrap()));
    }
    assert_eq!(minimum_span(&mut cursors), expected);
    for (compressed, plain) in encoded.iter().zip(&lists) {
        let mut cursor = Cursor::new(compressed);
        for target in (0..12).chain([u32::MAX - 1, u32::MAX]) {
            assert_eq!(cursor.seek(target), plain.contains(&target));
        }
    }
}

#[test]
fn extremes_duplicates_and_empty_input() {
    check(vec![]);
    check(vec![
        vec![0, 0, 3, u32::MAX - 1, u32::MAX],
        vec![0, 1, 4, 4, u32::MAX],
    ]);
    check(vec![vec![0, u32::MAX], vec![1, u32::MAX - 1]]);
    check(vec![vec![0], vec![u32::MAX]]);
    check(vec![
        vec![u32::MAX, u32::MAX],
        vec![0, u32::MAX],
        vec![u32::MAX - 1],
    ]);
    check(vec![vec![1, 1, 3], vec![1, 4, 5], vec![0, 1, 10]]);
}

#[test]
fn generated_windows() {
    let mut settings = Settings::new()
        .database(Some(
            concat!(env!("CARGO_TARGET_TMPDIR"), "/hegel").to_owned(),
        ))
        .database_key("windows");
    if std::env::var_os("HEGEL_TEST_CASES").is_none() {
        settings = settings.test_cases(512);
    }
    Hegel::new(|tc: TestCase| {
        let positions = gs::vecs(gs::integers::<u32>().max_value(30))
            .min_size(1)
            .max_size(6);
        check(tc.draw(gs::vecs(positions).max_size(5)));
    })
    .settings(settings)
    .run();
}
