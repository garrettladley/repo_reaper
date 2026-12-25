//! Terminal escaping and colors for text output.
//!
//! Ranked hits take each part's style from a [`theme::Theme`]. Regex matches
//! use the fixed ripgrep colors below, which the default theme shares. Every
//! styled run ends with a reset before its newline, so a pager or `head` never
//! inherits a color.

use std::{
    env,
    io::{self, Write},
    path::Path,
};

use repo_reaper_one_indexed::OneIndexed;
use repo_reaper_passages::Passage;

use crate::ColorChoice;

pub(crate) mod theme;

use theme::{Style, Theme};

pub(crate) const PATH_COLOR: &str = "\x1b[35m";
pub(crate) const LOCATION_COLOR: &str = "\x1b[32m";
pub(crate) const MATCH_COLOR: &str = "\x1b[1;31m";
pub(crate) const RESET: &str = "\x1b[0m";

/// How ranked text is written for its reader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Terminal {
    /// Print control characters other than newline and tab as escapes, so
    /// source text cannot drive the terminal.
    pub(crate) escape: bool,
    /// Style paths, line ranges and source syntax.
    pub(crate) color: bool,
    /// Draw exact colors instead of the nearest of 256.
    pub(crate) truecolor: bool,
    pub(crate) theme: &'static Theme,
}

impl Default for Terminal {
    /// Plain, unescaped text, as JSON and batch output use.
    fn default() -> Self {
        Self {
            escape: false,
            color: false,
            truecolor: false,
            theme: &theme::ANSI,
        }
    }
}

impl Terminal {
    /// Escapes for a terminal, and colors it unless `choice` or `NO_COLOR` says not to.
    pub(crate) fn new(choice: ColorChoice, theme: &'static Theme, is_terminal: bool) -> Self {
        let color = choice.enabled(is_terminal);
        let truecolor = env::var("COLORTERM").is_ok_and(|v| v == "truecolor" || v == "24bit");
        Self {
            escape: is_terminal,
            color,
            truecolor,
            theme,
        }
    }

    /// Writes a path, escaped as a whole if it holds a control character.
    pub(crate) fn path(self, out: &mut impl Write, path: &Path) -> io::Result<()> {
        let path = path.to_string_lossy();
        self.paint(out, self.theme.path, |out| {
            if self.escape && path.contains(char::is_control) {
                write!(out, "{}", path.escape_debug())
            } else {
                out.write_all(path.as_bytes())
            }
        })
    }

    /// Writes `:start-end` and a newline.
    pub(crate) fn range(self, out: &mut impl Write, passage: &Passage<'_>) -> io::Result<()> {
        out.write_all(b":")?;
        self.paint(out, self.theme.range, |out| {
            write!(out, "{}-{}", passage.start, passage.end)
        })?;
        writeln!(out)
    }

    /// Writes ` score=S` and a newline, for a hit printed without an excerpt.
    pub(crate) fn score(self, out: &mut impl Write, score: f64) -> io::Result<()> {
        out.write_all(b" ")?;
        self.paint(out, Style::DIM, |out| write!(out, "score={score:.6}"))?;
        writeln!(out)
    }

    /// Writes an excerpt of `path`, styled by its syntax when color is on.
    ///
    /// `source` is the whole file the passage was cut from, if it is at hand.
    /// It lets an excerpt that starts inside a comment or string be colored as one.
    pub(crate) fn excerpt(
        self,
        out: &mut impl Write,
        path: &Path,
        passage: &Passage<'_>,
        source: Option<&str>,
    ) -> io::Result<()> {
        let content = passage.content;
        let mut at = 0;
        if self.color {
            for (style, span) in syntax::spans(self.theme, path, passage, source) {
                self.text(out, &content[at..span.start])?;
                self.styled(out, style, &content[span.start..span.end])?;
                at = span.end;
            }
        }
        self.text(out, &content[at..])
    }

    fn paint(
        self,
        out: &mut impl Write,
        style: Style,
        write: impl FnOnce(&mut dyn Write) -> io::Result<()>,
    ) -> io::Result<()> {
        if !self.color || style.is_plain() {
            return write(out);
        }
        style.start(out, self.truecolor)?;
        write(out)?;
        out.write_all(RESET.as_bytes())
    }

    fn styled(self, out: &mut impl Write, style: Style, text: &str) -> io::Result<()> {
        for line in text.split_inclusive('\n') {
            let (body, newline) = line
                .strip_suffix('\n')
                .map_or((line, false), |body| (body, true));
            if !body.is_empty() {
                self.paint(out, style, |out| self.text(out, body))?;
            }
            if newline {
                out.write_all(b"\n")?;
            }
        }
        Ok(())
    }

    fn text(self, out: &mut (impl Write + ?Sized), text: &str) -> io::Result<()> {
        if !self.escape || !text.contains(|c: char| c.is_control() && !matches!(c, '\n' | '\t')) {
            return out.write_all(text.as_bytes());
        }
        for c in text.chars() {
            if c.is_control() && !matches!(c, '\n' | '\t') {
                write!(out, "{}", c.escape_debug())?;
            } else {
                write!(out, "{c}")?;
            }
        }
        Ok(())
    }
}

const PREVIEW_PATH: &str = "src/retry.rs";
const PREVIEW: &str = "\
/// Retries a request until it succeeds.
#[derive(Debug)]
pub struct Retry {
    limit: u32,
}

fn retry(url: &str) -> Result<String, Error> {
    let backoff = 250; // milliseconds
    fetch(url, \"GET\", backoff)
}
";

/// Prints every theme's name. With color on, each name is followed by a
/// sample hit drawn in that theme, as ranked text would be.
pub(crate) fn list_themes(out: &mut impl Write, terminal: Terminal) -> io::Result<()> {
    let passage = Passage {
        start: OneIndexed::MIN,
        end: OneIndexed::new(PREVIEW.lines().count()).expect("nonempty preview"),
        start_byte: 0,
        end_byte: PREVIEW.len(),
        content: PREVIEW,
        coverage: 0,
    };
    for theme in theme::all() {
        writeln!(out, "{}", theme.name)?;
        if terminal.color {
            let terminal = Terminal { theme, ..terminal };
            terminal.path(out, Path::new(PREVIEW_PATH))?;
            terminal.range(out, &passage)?;
            terminal.excerpt(out, Path::new(PREVIEW_PATH), &passage, Some(PREVIEW))?;
            writeln!(out)?;
        }
    }
    out.flush()
}

#[cfg(feature = "highlight")]
mod syntax {
    use std::path::Path;

    use repo_reaper_highlight::{Highlight, highlight};
    use repo_reaper_passages::Passage;
    use repo_reaper_types::{ByteSpan, FileType};

    use super::theme::{Style, Theme};

    fn style(theme: &Theme, highlight: Highlight) -> Style {
        match highlight {
            Highlight::Attribute => theme.attribute,
            Highlight::Comment => theme.comment,
            Highlight::Constant => theme.constant,
            Highlight::Function => theme.function,
            Highlight::Keyword => theme.keyword,
            Highlight::String => theme.string,
            Highlight::Type => theme.r#type,
        }
    }

    /// The most source parsed before an excerpt, so a hit deep in a large file
    /// costs about as much as one near its top. A comment or string that opens
    /// further back is not seen.
    const BEFORE: usize = 8 * 1024;
    /// The most source parsed after an excerpt, to complete a function or type
    /// that the excerpt cuts off.
    const AFTER: usize = 2 * 1024;

    /// Styled byte ranges of `passage.content`, or none for an unknown language.
    pub(super) fn spans(
        theme: &Theme,
        path: &Path,
        passage: &Passage<'_>,
        source: Option<&str>,
    ) -> Vec<(Style, ByteSpan)> {
        let content = passage.content;
        let (text, offset) = match source
            .filter(|source| source.get(passage.start_byte..passage.end_byte) == Some(content))
        {
            Some(source) => {
                let (start, end) = (passage.start_byte, passage.end_byte);
                let bytes = source.as_bytes();
                // Cut at line ends, which are always character boundaries.
                let from = start.checked_sub(BEFORE).map_or(0, |cut| {
                    bytes[cut..start]
                        .iter()
                        .position(|&b| b == b'\n')
                        .map_or(start, |newline| cut + newline + 1)
                });
                let limit = (end + AFTER).min(bytes.len());
                let to = bytes[limit..]
                    .iter()
                    .position(|&b| b == b'\n')
                    .map_or(bytes.len(), |newline| limit + newline + 1);
                (&source[from..to], start - from)
            }
            None => (content, 0),
        };
        let within = ByteSpan {
            start: offset,
            end: offset + content.len(),
        };
        // Coloring is cosmetic: a grammar that fails leaves the excerpt plain.
        let Ok(Some(spans)) = highlight(FileType::detect(path), path, text, within) else {
            return Vec::new();
        };
        spans
            .into_iter()
            .map(|s| {
                let span = ByteSpan {
                    start: s.span.start - within.start,
                    end: s.span.end - within.start,
                };
                (style(theme, s.highlight), span)
            })
            .collect()
    }
}

#[cfg(not(feature = "highlight"))]
mod syntax {
    use std::path::Path;

    use repo_reaper_passages::Passage;
    use repo_reaper_types::ByteSpan;

    use super::theme::{Style, Theme};

    /// Builds without the `highlight` feature leave source plain.
    pub(super) fn spans(
        _theme: &Theme,
        _path: &Path,
        _passage: &Passage<'_>,
        _source: Option<&str>,
    ) -> Vec<(Style, ByteSpan)> {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use repo_reaper_passages::Passage;

    use super::{LOCATION_COLOR, OneIndexed, PATH_COLOR, RESET, Terminal, list_themes, theme};
    use crate::ColorChoice;

    fn passage(content: &str) -> Passage<'_> {
        Passage {
            start: OneIndexed::MIN,
            end: OneIndexed::new(content.lines().count()).unwrap(),
            start_byte: 0,
            end_byte: content.len(),
            content,
            coverage: 1,
        }
    }

    fn render(terminal: Terminal, path: &str, content: &str) -> String {
        let mut out = Vec::new();
        let passage = passage(content);
        terminal.path(&mut out, Path::new(path)).unwrap();
        terminal.range(&mut out, &passage).unwrap();
        terminal
            .excerpt(&mut out, Path::new(path), &passage, None)
            .unwrap();
        String::from_utf8(out).unwrap()
    }

    fn colored(escape: bool) -> Terminal {
        Terminal {
            escape,
            color: true,
            ..Terminal::default()
        }
    }

    #[test]
    fn flags_and_no_color_choose_color_only_for_text_output() {
        for terminal in [false, true] {
            assert!(Terminal::new(ColorChoice::Always, &theme::ANSI, terminal).color);
            let never = Terminal::new(ColorChoice::Never, &theme::ANSI, terminal);
            assert!(!never.color);
            assert_eq!(never.escape, terminal);
        }
        assert!(!Terminal::new(ColorChoice::Auto, &theme::ANSI, false).color);
    }

    #[test]
    fn plain_output_is_unchanged_by_the_color_code() {
        let content = "fn run() {}\n\t// tab\n";
        let plain = render(Terminal::default(), "a.rs", content);
        assert_eq!(plain, "a.rs:1-2\nfn run() {}\n\t// tab\n");
    }

    #[test]
    #[cfg(feature = "highlight")]
    fn colors_syntax_and_resets_before_every_newline() {
        let out = render(colored(false), "a.rs", "/* two\nlines */ fn run() {}\n");
        assert_eq!(
            out,
            "\x1b[35ma.rs\x1b[0m:\x1b[32m1-2\x1b[0m\n\
             \x1b[2m/* two\x1b[0m\n\
             \x1b[2mlines */\x1b[0m \x1b[35mfn\x1b[0m \x1b[34mrun\x1b[0m() {}\n"
        );
    }

    #[test]
    #[cfg(feature = "highlight")]
    fn a_hit_deep_in_a_file_is_colored_with_bounded_context() {
        let filler = "// filler line\n".repeat(4000);
        for opener in ["", "/*\n"] {
            let source = format!("{opener}{filler}fn deep() {{}}\n");
            let start_byte = source.rfind("fn deep").unwrap();
            let line = OneIndexed::from_zero_indexed(source[..start_byte].lines().count());
            let passage = Passage {
                start: line,
                end: line,
                start_byte,
                end_byte: source.len(),
                content: &source[start_byte..],
                coverage: 1,
            };
            let mut out = Vec::new();
            colored(false)
                .excerpt(&mut out, Path::new("a.rs"), &passage, Some(&source))
                .unwrap();
            let out = String::from_utf8(out).unwrap();
            // Past the context window an unclosed comment is no longer seen.
            assert_eq!(
                out, "\x1b[35mfn\x1b[0m \x1b[34mdeep\x1b[0m() {}\n",
                "{opener:?}"
            );
        }
    }

    #[test]
    fn source_escapes_stay_escaped_inside_and_outside_colors() {
        let out = render(
            colored(true),
            "a\x1b.rs",
            "let s = \"\x1b[2J\"; // \x07\x1b]0;x\x07\n",
        );
        let ours = ["\x1b[0m", "\x1b[2m", "\x1b[32m", "\x1b[35m"];
        let mut rest = out.clone();
        for code in ours {
            rest = rest.replace(code, "");
        }
        assert!(!rest.contains('\x1b') && !rest.contains('\x07'), "{out:?}");
        assert!(rest.starts_with("a\\u{1b}.rs:1-1\n"), "{rest:?}");
        assert!(rest.contains("\"\\u{1b}[2J\""), "{rest:?}");
    }

    #[test]
    fn the_default_theme_draws_paths_and_lines_as_regex_matches_do() {
        let out = render(colored(false), "notes.toml", "a = 1\n");
        assert_eq!(
            out,
            format!("{PATH_COLOR}notes.toml{RESET}:{LOCATION_COLOR}1-1{RESET}\na = 1\n")
        );
        let mut files = Vec::new();
        let terminal = colored(false);
        terminal.path(&mut files, Path::new("a.rs")).unwrap();
        terminal.score(&mut files, 0.5).unwrap();
        assert_eq!(
            String::from_utf8(files).unwrap(),
            format!("{PATH_COLOR}a.rs{RESET} \x1b[2mscore=0.500000{RESET}\n")
        );
    }

    #[test]
    fn listing_without_color_prints_only_names() {
        let mut out = Vec::new();
        list_themes(&mut out, Terminal::default()).unwrap();
        let names: Vec<_> = theme::all().map(|theme| theme.name).collect();
        assert_eq!(String::from_utf8(out).unwrap(), names.join("\n") + "\n");
    }

    #[test]
    fn listing_with_color_previews_each_theme() {
        let mut out = Vec::new();
        list_themes(&mut out, colored(false)).unwrap();
        let out = String::from_utf8(out).unwrap();
        for theme in theme::all() {
            assert!(out.contains(&format!("{}\n", theme.name)), "{}", theme.name);
        }
        assert_eq!(out.matches("src/retry.rs").count(), theme::all().count());
    }
}
