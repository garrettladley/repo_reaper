//! Force split matches, adjacent repeats and late invalid source bytes.
#![no_main]

use libfuzzer_sys::fuzz_target;
use repo_reaper_regex_search::literal_offsets;

fuzz_target!(|data: (&str, &str, &[u8])| {
    let (prefix, needle, tail) = data;
    if needle.is_empty() || needle.len() > 64 || prefix.len() + tail.len() > 1024 {
        return;
    }
    let source = [
        prefix.as_bytes(),
        needle.as_bytes(),
        needle.as_bytes(),
        tail,
    ]
    .concat();
    let streamed = literal_offsets::<7>(&source, needle);
    let Ok(text) = str::from_utf8(&source) else {
        assert!(streamed.is_err());
        return;
    };
    let expected = text.match_indices(needle).map(|(start, _)| {
        (
            start,
            text[..start].bytes().filter(|&b| b == b'\n').count() + 1,
        )
    });
    assert!(streamed.unwrap().unwrap().into_iter().eq(expected));
});
