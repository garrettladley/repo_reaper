//! Differential oracle for the fallback comment field.

use super::extract_comments;

/// Compare all three unrestricted searches on every suffix. In the existing
/// index format, "//" only strips the first slash, and an unfinished block
/// gains a newline even on the last line.
fn unrestricted(text: &str) -> Vec<String> {
    let mut comments = Vec::new();
    let mut pending = None;
    for mut line in text.lines() {
        loop {
            let mut block = if let Some(previous) = pending.take() {
                previous
            } else {
                let Some((start, marker)) = ["//", "#", "/*"]
                    .into_iter()
                    .filter_map(|marker| line.find(marker).map(|i| (i, marker)))
                    .min()
                else {
                    break;
                };
                if marker != "/*" {
                    comments.push(line[start + 1..].to_owned());
                    break;
                }
                line = &line[start + 2..];
                String::new()
            };
            if let Some((end, rest)) = line.split_once("*/") {
                block.push_str(end);
                comments.push(block);
                line = rest;
            } else {
                block.push_str(line);
                block.push('\n');
                pending = Some(block);
                break;
            }
        }
    }
    comments.extend(pending);
    comments
}

#[test]
fn overlapping_slash_starts_a_line_comment() {
    assert_eq!(
        extract_comments("λ/*δ*/é//*x*/#y\r\n#a/*b*/\n/*c\r\n*/ /**/ /*d"),
        ["δ", "/*x*/#y", "a/*b*/", "c\n", "", "d\n"]
    );
}

#[test]
fn every_short_sequence_of_markers_and_line_breaks() {
    fn visit(text: &mut String, remaining: u8) {
        assert_eq!(extract_comments(text), unrestricted(text), "{text:?}");
        if remaining != 0 {
            for ch in ['/', '*', '#', '\n', 'β'] {
                text.push(ch);
                visit(text, remaining - 1);
                text.pop();
            }
        }
    }
    visit(&mut String::new(), 7);
}

quickcheck::quickcheck! {
    fn mixed_markers_and_unicode(parts: Vec<(u8, char)>) -> bool {
        let mut text = String::new();
        for (choice, ch) in parts {
            match choice % 9 {
                0 => text.push_str("/*"),
                1 => text.push_str("*/"),
                2 => text.push_str("//"),
                3 => text.push('#'),
                4 => text.push_str("\r\n"),
                5 => text.push('/'),
                _ => text.push(ch),
            }
        }
        extract_comments(&text) == unrestricted(&text)
    }
}
