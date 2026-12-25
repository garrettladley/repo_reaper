//! Force split matches, adjacent repeats and late invalid source bytes.
#![no_main]

use std::sync::LazyLock;

use libfuzzer_sys::fuzz_target;
use regex::Regex;
use repo_reaper_regex_search::{line_matches, literal_offsets};

static PATTERNS: LazyLock<[Regex; 5]> = LazyLock::new(|| {
    [
        r".+",
        r"[a-z]+",
        r"(?i)[A-Z]{1,3}",
        r"[α-ω]+|[0-9]+",
        r"a[^\n]*?b",
    ]
    .map(|p| Regex::new(p).unwrap())
});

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
    let regex = &PATTERNS[needle.len() % PATTERNS.len()];
    let lines = line_matches::<32>(&source, regex);
    let Ok(text) = str::from_utf8(&source) else {
        assert!(streamed.is_err());
        assert!(!matches!(lines, Ok(Some(_))));
        return;
    };
    let expected = text.match_indices(needle).map(|(start, _)| {
        (
            start,
            text[..start].bytes().filter(|&b| b == b'\n').count() + 1,
        )
    });
    assert!(
        streamed
            .unwrap()
            .unwrap()
            .into_iter()
            .map(|(offset, line)| (offset, line.get()))
            .eq(expected)
    );
    if let Some(rows) = lines.unwrap() {
        let mut hits = regex.find_iter(text);
        for row in rows {
            let m = hits.next().unwrap();
            let line = text[..m.start()].bytes().filter(|&b| b == b'\n').count() + 1;
            assert_eq!(row.line_range.start().get(), line);
            assert_eq!(row.line_range.end().get(), line);
            assert_eq!(row.byte_range, m.range());
            assert_eq!(row.matched_text, m.as_str());
        }
        assert!(hits.next().is_none());
    }
});
