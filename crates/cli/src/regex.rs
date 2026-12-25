use std::{
    io::{self, BufWriter, Write},
    path::Path,
};

use anyhow::Result;
use repo_reaper_regex_search::{RegexMatchRef, RegexSearchEngine};

pub(crate) fn run(
    directory: &Path,
    pattern: &str,
    respect_gitignore: bool,
    json: bool,
) -> Result<bool> {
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
            print_regex_match(&mut output, row)?;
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
    start: usize,
    end: usize,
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

fn print_regex_match(output: &mut impl Write, match_: RegexMatchRef<'_>) -> io::Result<()> {
    let line_start = match_.line_range.start();
    let line_end = match_.line_range.end();
    let matched_text = MatchText(match_.matched_text);
    writeln!(
        output,
        "{path}:bytes {byte_start}..{byte_end}:lines {line_start}..{line_end}: {matched_text}",
        path = match_.path.display(),
        byte_start = match_.byte_range.start,
        byte_end = match_.byte_range.end,
    )
}

struct MatchText<'a>(&'a str);

impl std::fmt::Display for MatchText<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut from = 0;
        for (offset, c) in self.0.char_indices() {
            if matches!(c, ' '..='~') && !matches!(c, '\\' | '\'' | '"') {
                continue;
            }
            f.write_str(&self.0[from..offset])?;
            std::fmt::Display::fmt(&c.escape_debug(), f)?;
            from = offset + c.len_utf8();
        }
        f.write_str(&self.0[from..])
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn streamed_regex_text_matches_per_character_escaping() {
        let ascii = String::from_iter((0..=u8::MAX).map(char::from));
        for text in [ascii.as_str(), "", "no escapes", "λ\n🍕'\u{301}\\\t\""] {
            let old: String = text.chars().flat_map(char::escape_debug).collect();
            assert_eq!(format!("{}", super::MatchText(text)), old);
        }
    }
}
