//! Compare committed starting positions with a full-width integer model.
use hegel::{Hegel, Settings, TestCase, generators as gs};
use repo_reaper_search_kernel::literal_frontier;

#[test]
fn literal_starts_match_unbounded_model() {
    let settings = Settings::new()
        .database(Some(
            concat!(env!("CARGO_TARGET_TMPDIR"), "/hegel").to_owned(),
        ))
        .database_key("literal_frontier");
    Hegel::new(|tc: TestCase| {
        let available = tc.draw(gs::integers::<usize>());
        let through = tc.draw(gs::integers::<usize>().max_value(available));
        let width = tc.draw(gs::integers::<usize>().min_value(1));
        let cut = literal_frontier(available, through, width);
        let settled = |i: usize| i < through || i as u128 + width as u128 <= available as u128;
        assert!(!settled(cut));
        if cut > 0 {
            assert!(settled(cut - 1));
        }
    })
    .settings(settings)
    .run();
}
