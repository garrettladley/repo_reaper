//! Input: a pattern, a NUL, then a text.
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(data) = std::str::from_utf8(data) else {
        return;
    };
    let (pattern, text) = data.split_once('\0').unwrap_or((data, ""));
    repo_reaper_fuzz::check(pattern, text, text.as_bytes());
});
