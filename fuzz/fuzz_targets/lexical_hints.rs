#![no_main]

use std::path::Path;

use libfuzzer_sys::fuzz_target;
use repo_reaper_code_intelligence::Hints;
use repo_reaper_documents::StaticQualitySignals;
use repo_reaper_text_kernel::{closing_quote, next_delimiter};
use repo_reaper_types::{DocumentField, FileType};

const FILE_TYPES: [FileType; 11] = [
    FileType::Rust,
    FileType::Python,
    FileType::JavaScript,
    FileType::TypeScript,
    FileType::Go,
    FileType::Markdown,
    FileType::Toml,
    FileType::Yaml,
    FileType::Json,
    FileType::Shell,
    FileType::UnknownText,
];

fuzz_target!(|input: &[u8]| {
    if input.len() > 8192 {
        return;
    }
    let source = String::from_utf8_lossy(input);
    let mut start = 0;
    for (i, &byte) in input.iter().enumerate() {
        if b"\"#'-/`".contains(&byte) {
            assert_eq!(next_delimiter(input, start), i);
            start = i + 1;
        }
    }
    assert_eq!(next_delimiter(input, start), input.len());
    let hints = Hints::scan(&source);
    let mut shared = Hints::default();
    let mut lines = source.lines().map(str::trim_ascii_start);
    StaticQualitySignals::analyze_with(Path::new("input"), &source, source.len() as u64, |line| {
        assert_eq!(lines.next(), Some(line));
        shared.push_line(line);
    });
    assert_eq!(lines.next(), None);
    let typed = FILE_TYPES.map(|file_type| {
        let mut hints = Hints::for_file_type(file_type);
        for line in source.lines() {
            hints.push_line(line.trim_ascii_start());
        }
        hints
    });
    for field in DocumentField::ALL {
        assert_eq!(hints.fragments(field), shared.fragments(field));
        for hints in &typed {
            let mut previous = 0;
            for &fragment in hints.fragments(field) {
                let start = fragment.as_ptr().addr() - source.as_ptr().addr();
                assert!(start >= previous);
                previous = start + fragment.len();
                assert_eq!(source.get(start..previous), Some(fragment));
            }
        }
    }
    for delimiter in [b'"', b'\'', b'`'] {
        for width in [1, 3] {
            let mut escaped = false;
            let want = input.iter().enumerate().find_map(|(i, &byte)| {
                let hit = !escaped && input[i..].starts_with(&[delimiter; 3][..width]);
                escaped = !escaped && byte == b'\\';
                hit.then_some(i)
            });
            assert_eq!(closing_quote(input, 0, delimiter, width == 3), want);
        }
    }
});
