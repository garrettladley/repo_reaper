//! Compare slot concatenation with independent mixed-radix arithmetic.
use hegel::{Hegel, Settings, TestCase, generators as gs};
use repo_reaper_position_kernel::{hit_width, pop_hit, prepend_hit};

#[test]
fn boundary_rejections() {
    for (count, extent) in [(1, 1 << 28), (2, 1 << 13), (3, 1 << 8)] {
        let width = hit_width(count).unwrap();
        let max_tail = u64::MAX >> (60 / count);
        assert_eq!(
            prepend_hit(width, 15, extent - 1, extent - 1, max_tail),
            Some(u64::MAX)
        );
        assert_eq!(prepend_hit(width, 0, extent, 0, 0), None);
        assert_eq!(prepend_hit(width, 16, 0, 0, 0), None);
        assert_eq!(prepend_hit(width, 0, 0, 1, 0), None);
        assert_eq!(prepend_hit(width, 0, 0, 0, max_tail + 1), None);
    }
    for count in [0, 4, u32::MAX] {
        assert!(hit_width(count).is_none());
    }
}

#[test]
fn tagged_fields_match_radix_model() {
    let mut settings = Settings::new()
        .database(Some(
            concat!(env!("CARGO_TARGET_TMPDIR"), "/hegel").to_owned(),
        ))
        .database_key("inline_hits");
    if std::env::var_os("HEGEL_TEST_CASES").is_none() {
        settings = settings.test_cases(512);
    }
    Hegel::new(|tc: TestCase| {
        let count = 1 + tc.draw(gs::integers::<u32>().max_value(2));
        let width = hit_width(count).unwrap();
        let base = 1u32 << ((60 / count - 4) / 2);
        let mut model = u128::from(count);
        let mut word = u64::from(count);
        let mut inputs = Vec::new();
        for _ in 0..count {
            let field = tc.draw(gs::integers::<u32>().max_value(15));
            let last = tc.draw(gs::integers::<u32>().max_value(base - 1));
            let pos = tc.draw(gs::integers::<u32>().max_value(last));
            let b = u128::from(base);
            model = ((model * b + u128::from(pos)) * b + u128::from(last)) * 16 + u128::from(field);
            word = prepend_hit(width, field, last, pos, word).unwrap();
            inputs.push((field, last, pos));
        }
        assert_eq!(u128::from(word), model);
        assert_eq!(word >> 60, u64::from(count));
        for hit in inputs.into_iter().rev() {
            let (field, last, pos, tail) = pop_hit(word, width);
            assert_eq!((field, last, pos), hit);
            word = tail;
        }
        assert_eq!(word, u64::from(count));
    })
    .settings(settings)
    .run();
}
