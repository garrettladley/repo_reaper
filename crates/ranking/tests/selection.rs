//! Checks that top-k selection matches a full sort.

mod support;

use hegel::{Hegel, Settings, TestCase, generators as gs};

#[test]
fn selective_ranking_matches_full_sort() {
    let settings = Settings::new()
        .database(Some(
            concat!(env!("CARGO_TARGET_TMPDIR"), "/hegel").to_owned(),
        ))
        .database_key("ranked_files");
    Hegel::new(|tc: TestCase| {
        let kind = tc.draw(gs::integers::<u8>());
        let limit = tc.draw(gs::integers::<usize>().max_value(40));
        let files = tc.draw(gs::vecs(gs::integers::<u8>()).max_size(160));
        support::check(kind, limit, &files);
    })
    .settings(settings)
    .run();
}
