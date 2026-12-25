use std::{
    io::{self, BufWriter, IsTerminal, Write},
    path::Path,
};

use anyhow::Result;
use repo_reaper_one_indexed::OneIndexed;
use repo_reaper_regex_search::{RegexMatchRef, RegexSearchEngine};

pub(crate) fn run(
    directory: &Path,
    pattern: &str,
    respect_gitignore: bool,
    json: bool,
    color: crate::ColorChoice,
) -> Result<bool> {
    let terminal = io::stdout().is_terminal();
    let text = Text {
        terminal,
        color: color.enabled(terminal),
    };
    crate::root::check(directory)?;
    let mut output = BufWriter::new(io::stdout().lock());
    let engine = RegexSearchEngine::new(directory).with_respect_gitignore(respect_gitignore);
    let count = if json {
        let mut rows = JsonRows::new(&mut output);
        let count = engine.visit_borrowed(pattern, |row| rows.emit(row))?;
        rows.finish()?;
        count
    } else {
        let mut first = true;
        engine.visit_borrowed(pattern, |row| {
            print_regex_match(&mut output, row, text)?;
            if first {
                output.flush()?;
                first = false;
            }
            Ok(())
        })?
    };
    output.flush()?;
    Ok(count != 0)
}

pub(crate) fn batch(directory: &Path, respect_gitignore: bool) -> Result<()> {
    let mut index = None;
    let mut out = BufWriter::new(io::stdout().lock());
    crate::batch::requests(io::stdin().lock(), 0, |pattern| {
        let index = match &mut index {
            Some(index) => index,
            None => {
                crate::root::check(directory)?;
                index.insert(
                    RegexSearchEngine::new(directory)
                        .with_respect_gitignore(respect_gitignore)
                        .into_batch(),
                )
            }
        };
        let mut rows = JsonRows::new(&mut out);
        index.visit_borrowed(pattern, |row| rows.emit(row))?;
        rows.finish()?;
        out.flush()?;
        Ok(())
    })
}

#[derive(serde::Serialize)]
struct Hit<'a> {
    path: &'a Path,
    start_byte: usize,
    end_byte: usize,
    start: OneIndexed,
    end: OneIndexed,
    content: &'a str,
}

struct JsonRows<'a, W> {
    writer: &'a mut W,
    first: bool,
}

impl<'a, W: Write> JsonRows<'a, W> {
    fn new(writer: &'a mut W) -> Self {
        Self {
            writer,
            first: true,
        }
    }

    fn emit(&mut self, hit: RegexMatchRef<'_>) -> io::Result<()> {
        self.writer
            .write_all(if self.first { b"[" } else { b"," })?;
        self.first = false;
        serde_json::to_writer(
            &mut self.writer,
            &Hit {
                path: hit.path,
                start_byte: hit.byte_range.start,
                end_byte: hit.byte_range.end,
                start: *hit.line_range.start(),
                end: *hit.line_range.end(),
                content: hit.matched_text,
            },
        )?;
        Ok(())
    }

    fn finish(self) -> io::Result<()> {
        self.writer
            .write_all(if self.first { b"[]\n" } else { b"]\n" })
    }
}

/// Prints a match as `grep -n -o` would: `PATH:LINE:TEXT`, with one line for each
/// source line the match covers, as `rg -U -o` does for a multiline match.
fn print_regex_match(
    output: &mut impl Write,
    match_: RegexMatchRef<'_>,
    text: Text,
) -> io::Result<()> {
    use crate::color::{LOCATION_COLOR, MATCH_COLOR, PATH_COLOR, RESET};
    let (path_on, line_on, match_on, off) = if text.color {
        (PATH_COLOR, LOCATION_COLOR, MATCH_COLOR, RESET)
    } else {
        ("", "", "", "")
    };
    let path = match_.path.to_string_lossy();
    let matched = match_.matched_text;
    // A final newline ends the last line rather than starting another.
    let body = matched.strip_suffix('\n').unwrap_or(matched);
    for (offset, line) in body.split('\n').enumerate() {
        let number = match_
            .line_range
            .start()
            .checked_add(offset)
            .ok_or(io::ErrorKind::InvalidData)?;
        output.write_all(path_on.as_bytes())?;
        write_text(output, &path, text.terminal)?;
        write!(output, "{off}:{line_on}{number}{off}:{match_on}")?;
        write_text(output, line, text.terminal)?;
        writeln!(output, "{off}")?;
    }
    Ok(())
}

/// How text matches are printed. JSON ignores it.
#[derive(Clone, Copy)]
struct Text {
    /// Escape control characters other than tab, which a terminal would interpret.
    terminal: bool,
    color: bool,
}

fn write_text(output: &mut impl Write, text: &str, terminal: bool) -> io::Result<()> {
    if !terminal || !text.contains(|c: char| c.is_control() && c != '\t') {
        return output.write_all(text.as_bytes());
    }
    for c in text.chars() {
        if c.is_control() && c != '\t' {
            write!(output, "{}", c.escape_debug())?;
        } else {
            write!(output, "{c}")?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use repo_reaper_regex_search::RegexMatchRef;

    use super::{OneIndexed, Text, print_regex_match};

    fn printed(text: &str, first_line: usize, terminal: bool) -> String {
        let first_line = OneIndexed::new(first_line).unwrap();
        let last = first_line.checked_add(text.matches('\n').count()).unwrap();
        let row = RegexMatchRef {
            path: Path::new("./a.rs"),
            byte_range: 0..text.len(),
            line_range: first_line..=last,
            matched_text: text,
        };
        let mut out = Vec::new();
        print_regex_match(
            &mut out,
            row,
            Text {
                terminal,
                color: false,
            },
        )
        .unwrap();
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn matches_print_like_grep_with_one_row_per_line() {
        assert_eq!(printed("fn rank", 2, false), "./a.rs:2:fn rank\n");
        assert_eq!(printed("", 7, false), "./a.rs:7:\n");
        assert_eq!(printed("a\nb\n", 3, false), "./a.rs:3:a\n./a.rs:4:b\n");
        assert_eq!(
            printed("a\n\nb", 3, false),
            "./a.rs:3:a\n./a.rs:4:\n./a.rs:5:b\n"
        );
    }

    #[test]
    fn an_overflowing_match_never_prints_the_same_line_twice() {
        let row = RegexMatchRef {
            path: Path::new("a.rs"),
            byte_range: 0..3,
            line_range: OneIndexed::MAX..=OneIndexed::MAX,
            matched_text: "a\nb",
        };
        let mut out = Vec::new();
        let text = Text {
            terminal: false,
            color: false,
        };
        let err = print_regex_match(&mut out, row, text).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert_eq!(out, format!("a.rs:{}:a\n", usize::MAX).as_bytes());
    }

    #[test]
    fn terminals_see_escaped_control_characters_and_pipes_the_bytes() {
        assert_eq!(
            printed("a\x1b[2Jb\tc\r", 1, true),
            "./a.rs:1:a\\u{1b}[2Jb\tc\\r\n"
        );
        assert_eq!(printed("a\x1b[2Jb", 1, false), "./a.rs:1:a\x1b[2Jb\n");
    }
}
