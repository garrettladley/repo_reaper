//! Match order, bytes and lines must agree with a direct scan, including empty ranges.
#![no_main]

use std::path::Path;

use libfuzzer_sys::fuzz_target;
use repo_reaper_regex_search::{CorpusDocument, RegexCorpus, TrigramIndex, signature_admits};

struct Corpus<'a>([&'a str; 3]);

impl RegexCorpus for Corpus<'_> {
    fn documents(&self) -> Vec<CorpusDocument> {
        self.0
            .iter()
            .enumerate()
            .map(|(i, text)| CorpusDocument {
                path: i.to_string().into(),
                content: (*text).to_owned(),
            })
            .collect()
    }

    fn read_document(&self, path: &Path) -> Option<String> {
        self.0
            .get(path.to_str()?.parse::<usize>().ok()?)
            .map(|s| (*s).to_owned())
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() > 1024 {
        return;
    }
    let Ok(input) = std::str::from_utf8(data) else {
        return;
    };
    let (pattern, text) = input.split_once('\0').unwrap_or((input, input));
    if pattern.len() > 96 {
        return;
    }
    let Ok(regex) = regex::RegexBuilder::new(pattern).size_limit(32768).build() else {
        return;
    };
    let padded = format!("α\n{text}\n{pattern}{text}");
    let docs = [text, pattern, &padded];
    let index = TrigramIndex::with_corpus(Corpus(docs));
    let result = index.search_regex(pattern).unwrap();
    let mut matches = result.matches.iter();
    for (i, doc) in docs.into_iter().enumerate() {
        if regex.is_match(doc) {
            assert!(signature_admits(pattern, doc));
        }
        let line = |end| {
            1 + doc.as_bytes()[..end]
                .iter()
                .filter(|&&b| b == b'\n')
                .count()
        };
        for found in regex.find_iter(doc) {
            let row = matches.next().unwrap();
            assert_eq!(row.path, Path::new(&i.to_string()));
            assert_eq!(row.byte_range, found.range());
            assert_eq!(row.line_range.start().get(), line(found.start()));
            assert_eq!(row.line_range.end().get(), line(found.end()));
            assert_eq!(row.matched_text, found.as_str());
        }
    }
    assert!(matches.next().is_none());
    if !pattern.is_empty() {
        let result = index.search_literal(pattern);
        let expected = docs
            .into_iter()
            .map(|s| s.matches(pattern).count())
            .sum::<usize>();
        assert_eq!(result.matches.len(), expected);
    }
});
