//! Independent byte-window model for variable-size document filters.
use hegel::{Hegel, Settings, TestCase, generators as gs};
use repo_reaper_search_kernel::{may_have_key, record_triples, triple_key};

#[test]
fn every_byte_triple_survives_collisions_and_folding() {
    let mut settings = Settings::new()
        .database(Some(
            concat!(env!("CARGO_TARGET_TMPDIR"), "/hegel").to_owned(),
        ))
        .database_key("triples");
    if std::env::var_os("HEGEL_TEST_CASES").is_none() {
        settings = settings.test_cases(512);
    }
    Hegel::new(|tc: TestCase| {
        let bytes = tc.draw(gs::vecs(gs::integers::<u8>()).max_size(128));
        let width = usize::from(tc.draw(gs::integers::<u8>().max_value(31)));
        let mut words = vec![0; width];
        let mut model = vec![0; width];
        record_triples(&mut words, &bytes);
        for window in bytes.windows(3) {
            let packed = u32::from_le_bytes([window[0], window[1], window[2], 0]);
            let key = ((u64::from(packed) * 2654435761) >> 16) as u16;
            assert_eq!(key, triple_key(window[0], window[1], window[2]));
            if width != 0 {
                model[(usize::from(key) / 16) & (width - 1)] |= 1u16 << (key % 16);
            }
            assert!(may_have_key(&words, key));
        }
        assert_eq!(model, words);
    })
    .settings(settings)
    .run();
}
