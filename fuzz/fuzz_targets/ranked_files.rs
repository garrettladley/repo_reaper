#![no_main]

use libfuzzer_sys::fuzz_target;

#[path = "../../crates/ranking/tests/support/mod.rs"]
mod support;

fuzz_target!(|input: &[u8]| {
    if let [kind, limit, files @ ..] = input {
        support::check(
            *kind,
            usize::from(limit % 41),
            &files[..files.len().min(160)],
        );
    }
});
