//! Lightweight, language-independent ranking hints. Only the content
//! analyzer determines which source tokens can be retrieved.

use repo_reaper_text_kernel::{closing_quote, keyword_end, next_delimiter};
use repo_reaper_types::{DocumentField, FileType};

/// Declared names, import lines, comments and strings borrowed from source text.
///
/// One set of rules covers almost every language, so results are approximate.
/// Only [`Hints::for_file_type`] adapts them to a language. A name counts as declared
/// when it follows a keyword such as `fn`, `def` or `class` at the start of a line,
/// after any modifiers such as `pub` or `async`. Comments open with `//`, `#` or `/*`,
/// or with `--` at the start of a line or after whitespace, but not with `#[` or
/// `#include`. Strings use single, double, triple or backtick quotes; only triple and
/// backtick strings may span lines.
///
/// ```
/// use repo_reaper_code_intelligence::Hints;
/// use repo_reaper_types::DocumentField;
///
/// let hints = Hints::scan(
///     "import os\n\
///      async def load(path): # read it\n\
///      \treturn open(path, \"rb\")",
/// );
///
/// assert_eq!(hints.fragments(DocumentField::Import), ["import os"]);
/// assert_eq!(hints.fragments(DocumentField::Symbol), ["load"]);
/// assert_eq!(hints.fragments(DocumentField::Comment), [" read it"]);
/// assert_eq!(hints.fragments(DocumentField::StringLiteral), ["rb"]);
/// ```
pub struct Hints<'a> {
    symbols: Vec<&'a str>,
    imports: Vec<&'a str>,
    comments: Vec<&'a str>,
    strings: Vec<&'a str>,
    continued: Option<Continued>,
    file_type: FileType,
}

/// Scans as [`FileType::UnknownText`], so `//`, `/*`, `#` and `--` can open a comment.
impl Default for Hints<'_> {
    fn default() -> Self {
        Self::for_file_type(FileType::UnknownText)
    }
}

#[derive(Clone, Copy)]
enum Continued {
    /// A block comment and how many closers it still needs.
    Comment(usize),
    String(u8, usize),
    /// A Rust raw string, closed by a quote and this many hashes.
    RawString(usize),
}

impl<'a> Hints<'a> {
    /// Starts an empty scan for one file, whose lines go to [`push_line`](Self::push_line).
    ///
    /// In Rust, a single quote opens a string only if it starts a char or byte
    /// literal. Lifetimes and loop labels are skipped. A double-quoted string may span
    /// lines, a raw string has no escapes and ends at its own hashes, and either one runs
    /// to the end of the file if unclosed. Block comments nest, and the text of an outer
    /// one keeps the markers of those inside it. A raw identifier such as `r#type` is
    /// declared as `type`.
    ///
    /// `--` opens a comment only in [`FileType::UnknownText`], the type of SQL, Lua and
    /// Haskell files. In every other type it is an operator, a flag or plain text.
    ///
    /// `//` and `/*` open comments in every type but Python, Shell, YAML, TOML and
    /// Markdown. There they are an operator or part of a path, glob or URL, so a comment
    /// in a Markdown code block is not found either.
    ///
    /// Where `#` opens a comment also depends on the type:
    ///
    /// - Python and TOML: anywhere outside a string.
    /// - Shell: at the start of a word, so not in `$#`, `${#name}` or `a#b`.
    /// - YAML: at the start of a line or after whitespace.
    /// - JavaScript and TypeScript: only in a line that starts with `#!`.
    /// - Markdown: only in a heading such as `## Usage`, whose text is recorded as a
    ///   comment.
    /// - Rust, Go and JSON: nowhere.
    /// - [`FileType::UnknownText`]: anywhere outside a string, except in `#[` and
    ///   `#include`.
    ///
    /// The remaining rules are the same for every type but Rust.
    ///
    /// ```
    /// use repo_reaper_code_intelligence::Hints;
    /// use repo_reaper_types::{DocumentField, FileType};
    ///
    /// let mut hints = Hints::for_file_type(FileType::Rust);
    /// hints.push_line("fn split<'a>(text: &'a str) { text.split('/') } // parts");
    ///
    /// assert_eq!(hints.fragments(DocumentField::StringLiteral), ["/"]);
    /// assert_eq!(hints.fragments(DocumentField::Comment), [" parts"]);
    ///
    /// hints.push_line("let usage = r#\"say \"hi\"");
    /// hints.push_line("fn or() // leave\"#;");
    ///
    /// assert_eq!(
    ///     hints.fragments(DocumentField::StringLiteral),
    ///     ["/", "say \"hi\"", "fn or() // leave"],
    /// );
    /// assert_eq!(hints.fragments(DocumentField::Symbol), ["split"]);
    ///
    /// hints.push_line("let x = y - --z; /* a /* b */ c */ // negate");
    ///
    /// assert_eq!(
    ///     hints.fragments(DocumentField::Comment),
    ///     [" parts", " a /* b */ c ", " negate"],
    /// );
    ///
    /// hints.push_line("fn r#type() {}");
    /// assert_eq!(hints.fragments(DocumentField::Symbol), ["split", "type"]);
    ///
    /// let mut shell = Hints::for_file_type(FileType::Shell);
    /// shell.push_line("grep --include \"*.rs\" ${#dirs} # search");
    ///
    /// assert_eq!(shell.fragments(DocumentField::StringLiteral), ["*.rs"]);
    /// assert_eq!(shell.fragments(DocumentField::Comment), [" search"]);
    ///
    /// shell.push_line("cp dist/* \"$out\" # copy");
    ///
    /// assert_eq!(shell.fragments(DocumentField::StringLiteral), ["*.rs", "$out"]);
    /// assert_eq!(shell.fragments(DocumentField::Comment), [" search", " copy"]);
    /// ```
    pub fn for_file_type(file_type: FileType) -> Self {
        Self {
            symbols: Vec::new(),
            imports: Vec::new(),
            comments: Vec::new(),
            strings: Vec::new(),
            continued: None,
            file_type,
        }
    }

    /// Scans all of `text` in one pass, trimming leading ASCII whitespace per line.
    ///
    /// The language is unknown here, so the text scans as [`FileType::UnknownText`]. A
    /// shell flag such as `--name`, a glob such as `dist/*` or a private field such as
    /// `#name` can pass for a comment, a Rust lifetime for an open quote, a raw string for
    /// a comment and the end of a nested comment for code. Use [`Hints::for_file_type`]
    /// when the file type is known.
    ///
    /// Malformed input is accepted. An unclosed comment, triple-quoted string or
    /// backtick string runs to the end of the text. Any other unclosed quote
    /// hides the rest of its line.
    ///
    /// ```
    /// use repo_reaper_code_intelligence::Hints;
    /// use repo_reaper_types::DocumentField;
    ///
    /// let hints = Hints::scan("  pub struct Cache;\n/* fn unused() {}\n*/ let n = 1;");
    ///
    /// // Text inside a comment does not declare a symbol.
    /// assert_eq!(hints.fragments(DocumentField::Symbol), ["Cache"]);
    /// assert_eq!(hints.fragments(DocumentField::Comment), [" fn unused() {}", ""]);
    /// ```
    #[cfg_attr(feature="tracing", tracing::instrument(name="rr.syntax.hints", level="debug", skip_all, fields(bytes=text.len())))]
    pub fn scan(text: &'a str) -> Self {
        let mut hints = Self::default();
        for line in text.lines() {
            hints.push_line(line.trim_ascii_start());
        }
        hints
    }

    /// Feed one line from the same source after trimming leading ASCII whitespace.
    ///
    /// Pass lines in order and without their line endings. Open comments and
    /// multi-line strings carry over to the next call. Empty lines add nothing.
    ///
    /// ```
    /// use repo_reaper_code_intelligence::Hints;
    /// use repo_reaper_types::DocumentField;
    ///
    /// let mut hints = Hints::default();
    /// hints.push_line("/* first");
    /// hints.push_line("second */ let mode = \"fast\";");
    ///
    /// assert_eq!(hints.fragments(DocumentField::Comment), [" first", "second "]);
    /// assert_eq!(hints.fragments(DocumentField::StringLiteral), ["fast"]);
    /// ```
    #[inline]
    pub fn push_line(&mut self, line: &'a str) {
        if line.is_empty() {
            return;
        }
        let start = if self.continued.is_none() {
            self.declaration(line);
            next_delimiter(line.as_bytes(), 0)
        } else {
            0
        };
        if start < line.len() {
            self.scan_line(line, start);
        }
    }

    /// Returns the fragments found for `field`, in source order.
    ///
    /// Symbols are bare names. Imports are whole lines, without their leading
    /// whitespace. Comments and strings omit their delimiters but keep inner
    /// whitespace, and give one fragment per non-empty line they cover. Every
    /// other field returns an empty slice.
    ///
    /// ```
    /// use repo_reaper_code_intelligence::Hints;
    /// use repo_reaper_types::DocumentField;
    ///
    /// let hints = Hints::scan("#include \"defs.h\"\nstruct Node {};");
    ///
    /// assert_eq!(hints.fragments(DocumentField::Import), ["#include \"defs.h\""]);
    /// assert_eq!(hints.fragments(DocumentField::StringLiteral), ["defs.h"]);
    /// assert_eq!(hints.fragments(DocumentField::Symbol), ["Node"]);
    /// assert!(hints.fragments(DocumentField::Content).is_empty());
    /// ```
    pub fn fragments(&self, field: DocumentField) -> &[&'a str] {
        match field {
            DocumentField::Symbol => &self.symbols,
            DocumentField::Import => &self.imports,
            DocumentField::Comment => &self.comments,
            DocumentField::StringLiteral => &self.strings,
            _ => &[],
        }
    }

    #[inline]
    fn declaration(&mut self, line: &'a str) {
        let mut tail = line;
        while let Some(end) = keyword_end(tail.as_bytes()) {
            let word = &tail[..end];
            tail = tail[end + 1..].trim_ascii_start();
            match word {
                "use" | "import" | "from" | "#include" | "require" => {
                    self.imports.push(line);
                }
                "pub" | "pub(crate)" | "async" | "unsafe" | "export" | "extern" | "public"
                | "static" | "protected" | "private" | "internal" | "abstract" | "default"
                | "final" | "override" => continue,
                word if repo_reaper_tokenizer::identifier::is_declaration_keyword(word) => {
                    if word == "func" && tail.starts_with('(') {
                        let Some((_, after)) = tail.split_once(')') else {
                            return;
                        };
                        tail = after.trim_ascii_start();
                    }
                    if tail.starts_with(['(', '{', '[']) {
                        return;
                    }
                    if self.file_type == FileType::Rust {
                        tail = tail.strip_prefix("r#").unwrap_or(tail);
                    }
                    if let Some(name) = repo_reaper_tokenizer::lexemes(tail).next() {
                        self.symbols.push(name);
                    }
                }
                _ => {}
            }
            break;
        }
    }

    fn scan_line(&mut self, line: &'a str, mut cursor: usize) {
        let rust = self.file_type == FileType::Rust;
        let slashes = has_slash_comments(self.file_type);
        let continued = &mut self.continued;
        let bytes = line.as_bytes();
        while cursor < bytes.len() {
            match *continued {
                Some(Continued::Comment(depth)) => {
                    let end = match closing_comment(bytes, cursor, depth, rust) {
                        Ok(end) => end,
                        Err(depth) => {
                            self.comments.push(&line[cursor..]);
                            *continued = Some(Continued::Comment(depth));
                            return;
                        }
                    };
                    self.comments.push(&line[cursor..end]);
                    cursor = end + 2;
                    *continued = None;
                }
                Some(Continued::String(quote, width)) => {
                    let Some(end) = closing_quote(bytes, cursor, quote, width == 3) else {
                        self.strings.push(&line[cursor..]);
                        return;
                    };
                    self.strings.push(&line[cursor..end]);
                    cursor = end + width;
                    *continued = None;
                }
                Some(Continued::RawString(hashes)) => {
                    let Some(end) = closing_raw_quote(line, cursor, hashes) else {
                        self.strings.push(&line[cursor..]);
                        return;
                    };
                    self.strings.push(&line[cursor..end]);
                    cursor = end + 1 + hashes;
                    *continued = None;
                }
                None => {
                    let b = bytes[cursor];
                    let next = bytes.get(cursor + 1).copied();
                    match (b, next) {
                        (b'/', _) if !slashes => cursor += 1,
                        (b'/', Some(b'*')) => {
                            cursor += 2;
                            *continued = Some(Continued::Comment(1));
                        }
                        (b'-', Some(b'-'))
                            if self.file_type != FileType::UnknownText
                                || cursor > 0 && !bytes[cursor - 1].is_ascii_whitespace() =>
                        {
                            cursor += 2
                        }
                        (b'/', Some(b'/')) | (b'-', Some(b'-')) => {
                            self.comments.push(&line[cursor + 2..]);
                            return;
                        }
                        (b'#', _) if hash_opens_comment(self.file_type, bytes, cursor) => {
                            self.comments.push(&line[cursor + 1..]);
                            return;
                        }
                        (b'\'', _) if rust && !opens_char_literal(&line[cursor + 1..]) => {
                            cursor += 1
                        }
                        (b'\'', _)
                            if !rust
                                && cursor != 0
                                && bytes[cursor - 1].is_ascii_alphanumeric() =>
                        {
                            cursor += 1
                        }
                        (b'"', _) if rust => {
                            *continued = Some(match raw_string_hashes(&line[..cursor]) {
                                Some(hashes) => Continued::RawString(hashes),
                                None => Continued::String(b, 1),
                            });
                            cursor += 1;
                        }
                        (b'\'' | b'"' | b'`', _) => {
                            let width = if next == Some(b) && bytes.get(cursor + 2) == Some(&b) {
                                3
                            } else {
                                1
                            };
                            cursor += width;
                            if width == 3 || b == b'`' {
                                *continued = Some(Continued::String(b, width));
                            } else if let Some(end) = closing_quote(bytes, cursor, b, false) {
                                self.strings.push(&line[cursor..end]);
                                cursor = end + width;
                            } else {
                                // An unterminated single-line quote has no
                                // closer in the remainder of this line.
                                return;
                            }
                        }
                        _ => cursor += 1,
                    }
                }
            }
            if continued.is_none() {
                cursor = next_delimiter(bytes, cursor);
            }
        }
    }
}

/// Whether `//` and `/*` open comments in files of this type.
fn has_slash_comments(file_type: FileType) -> bool {
    match file_type {
        FileType::Rust | FileType::JavaScript | FileType::TypeScript | FileType::Go => true,
        // JSONC and files such as `tsconfig.json` have them. In plain JSON, slashes
        // appear only inside strings.
        FileType::Json => true,
        // C, Java, CSS, PHP and SQL files have no type of their own.
        FileType::UnknownText => true,
        // `//` divides integers.
        FileType::Python => false,
        // Unquoted slashes belong to paths, globs and URLs. In Markdown they far
        // outnumber the comments in fenced code, and a glob would hide the rest of the
        // file. HTML comments do not use slashes, and `.mdx` files are `UnknownText`.
        FileType::Shell | FileType::Yaml | FileType::Toml | FileType::Markdown => false,
    }
}

/// Whether the `#` at `at` in `line` opens a comment, or a heading in Markdown.
/// The line has no leading whitespace, and the `#` is outside any string.
fn hash_opens_comment(file_type: FileType, line: &[u8], at: usize) -> bool {
    let next = line.get(at + 1);
    match file_type {
        // An attribute, a private field, or a syntax error.
        FileType::Rust | FileType::Go | FileType::Json => false,
        // A hashbang. Any other `#` names a private member.
        FileType::JavaScript | FileType::TypeScript => at == 0 && next == Some(&b'!'),
        FileType::Python | FileType::Toml => true,
        FileType::Yaml => at == 0 || line[at - 1].is_ascii_whitespace(),
        // These bytes end the word before them.
        FileType::Shell => {
            at == 0 || line[at - 1].is_ascii_whitespace() || b";&|()<>".contains(&line[at - 1])
        }
        // One to six hashes before a space or the end of the line.
        FileType::Markdown if at == 0 => {
            let level = line.iter().take_while(|&&b| b == b'#').count();
            level <= 6 && line.get(level).is_none_or(u8::is_ascii_whitespace)
        }
        FileType::Markdown => false,
        // Ruby, Perl and others, except for attributes in PHP and includes in C.
        FileType::UnknownText => next != Some(&b'[') && !line[at..].starts_with(b"#include"),
    }
}

/// The start of the `*/` in `line` from `start` that closes the last of `depth`
/// open comments, or how many are still open at the end of the line. `/*` opens
/// another comment only if they nest.
fn closing_comment(
    line: &[u8],
    start: usize,
    mut depth: usize,
    nests: bool,
) -> Result<usize, usize> {
    let mut cursor = start;
    while let Some(pair) = line.get(cursor..cursor + 2) {
        match pair {
            b"*/" if depth == 1 => return Ok(cursor),
            b"*/" => depth -= 1,
            b"/*" if nests => depth += 1,
            _ => {
                cursor += 1;
                continue;
            }
        }
        cursor += 2;
    }
    Err(depth)
}

/// Whether the text after a single quote in Rust continues a char or byte
/// literal: an escape, or one character and a closing quote. Otherwise the quote
/// belongs to a lifetime or a label.
fn opens_char_literal(tail: &str) -> bool {
    match tail.chars().next() {
        Some('\\') => true,
        Some('\'') | None => false,
        Some(c) => tail.as_bytes().get(c.len_utf8()) == Some(&b'\''),
    }
}

/// The number of hashes in the `r`, `br` or `cr` prefix that ends `head`, the
/// text before a double quote in Rust. `None` if the quote opens a normal string.
fn raw_string_hashes(head: &str) -> Option<usize> {
    let marker = head.trim_end_matches('#');
    let before = marker.strip_suffix('r')?;
    let before = before.strip_suffix(['b', 'c']).unwrap_or(before);
    (!before.ends_with(|c: char| c.is_alphanumeric() || c == '_'))
        .then_some(head.len() - marker.len())
}

/// The first double quote in `line` from `start` that `hashes` hashes follow.
fn closing_raw_quote(line: &str, start: usize, hashes: usize) -> Option<usize> {
    let tail = &line[start..];
    tail.match_indices('"')
        .map(|(i, _)| i)
        .find(|&i| {
            tail.as_bytes()[i + 1..]
                .get(..hashes)
                .is_some_and(|run| run.iter().all(|&b| b == b'#'))
        })
        .map(|i| start + i)
}

#[cfg(test)]
mod tests {
    use repo_reaper_types::{DocumentField::*, FileType};

    use super::Hints;

    fn scan_as(file_type: FileType, text: &str) -> Hints<'_> {
        let mut hints = Hints::for_file_type(file_type);
        for line in text.lines() {
            hints.push_line(line.trim_ascii_start());
        }
        hints
    }

    #[test]
    fn rust_lifetimes_and_labels_do_not_open_strings() {
        for code in [
            "fn f(x: &'a str) {}",
            "fn f<'a>(x: &'a str, y: &'b str) {}",
            "fn f<'a, 'b: 'a>(x: &'static str, y: Ref<'_, T>) {}",
            "'outer: loop { break 'outer; }",
            "impl<'é> Trait for &'é str {}",
            "where T: 'a,",
        ] {
            let text = format!("{code} // note\nlet s = \"after\";");
            let hints = scan_as(FileType::Rust, &text);
            assert_eq!(hints.fragments(Comment), [" note"], "{code}");
            assert_eq!(hints.fragments(StringLiteral), ["after"], "{code}");
        }
    }

    #[test]
    fn rust_char_and_byte_literals_are_strings() {
        for literal in [
            "a",
            r"\'",
            r"\\",
            "\"",
            "/",
            "#",
            "`",
            " ",
            r"\u{1F600}",
            "é",
            "😀",
        ] {
            for prefix in ["", "b", "x = ", "&'a T, "] {
                let text = format!("{prefix}'{literal}' // note\nfn next() {{}}");
                let hints = scan_as(FileType::Rust, &text);
                assert_eq!(hints.fragments(StringLiteral), [literal], "{text}");
                assert_eq!(hints.fragments(Comment), [" note"], "{text}");
                assert_eq!(hints.fragments(Symbol), ["next"], "{text}");
            }
        }
        let hints = scan_as(
            FileType::Rust,
            "'a'..='z' | b'0'..=b'9' => \"it's\", // note",
        );
        assert_eq!(hints.fragments(StringLiteral), ["a", "z", "0", "9", "it's"]);
        assert_eq!(hints.fragments(Comment), [" note"]);
    }

    #[test]
    fn rust_strings_span_lines_with_or_without_a_backslash() {
        let hints = scan_as(
            FileType::Rust,
            r##"let s = "first \
                fn hidden() # // \" 'x' /*

                last"; // note
            let t = "
            use nothing;
            "; fn_call("", "one"); // tail
            fn visible() {}"##,
        );
        assert_eq!(
            hints.fragments(StringLiteral),
            [
                "first \\",
                "fn hidden() # // \\\" 'x' /*",
                "last",
                "use nothing;",
                "",
                "",
                "one"
            ]
        );
        assert_eq!(hints.fragments(Comment), [" note", " tail"]);
        assert_eq!(hints.fragments(Symbol), ["visible"]);
        assert!(hints.fragments(Import).is_empty());
    }

    #[test]
    fn rust_raw_strings_end_at_their_own_hashes() {
        for (literal, body) in [
            (r#"r"a\""#, r"a\"),
            (r###"r#"a "b" # // c"#"###, r##"a "b" # // c"##),
            (r####"br##"a"# \"##"####, r##"a"# \"##),
            (r###"cr#"/* 'a"#"###, "/* 'a"),
            (r###"br"#""###, "#"),
            (r###"cr"--""###, "--"),
            (r###"r#""#"###, ""),
            (r###"(r#"""#"###, "\""),
        ] {
            let text = format!("{literal}, \"b\"; // note\nfn next() {{}}");
            let hints = scan_as(FileType::Rust, &text);
            assert_eq!(hints.fragments(StringLiteral), [body, "b"], "{text}");
            assert_eq!(hints.fragments(Comment), [" note"], "{text}");
            assert_eq!(hints.fragments(Symbol), ["next"], "{text}");
        }
        // Only a whole `r`, `br` or `cr` prefix makes a string raw.
        for prefix in ["", "b", "c", "bar", "_r", "xbr", "ér", "#"] {
            let text = format!(r#"{prefix}"a\"b" // note"#);
            let hints = scan_as(FileType::Rust, &text);
            assert_eq!(hints.fragments(StringLiteral), [r#"a\"b"#], "{text}");
            assert_eq!(hints.fragments(Comment), [" note"], "{text}");
        }
    }

    #[test]
    fn rust_raw_strings_span_lines() {
        let hints = scan_as(
            FileType::Rust,
            r###"let s = r##"one \
                fn hidden() {} "# still
                "##; // note
            fn visible() {}"###,
        );
        assert_eq!(
            hints.fragments(StringLiteral),
            ["one \\", "fn hidden() {} \"# still", ""]
        );
        assert_eq!(hints.fragments(Comment), [" note"]);
        assert_eq!(hints.fragments(Symbol), ["visible"]);
    }

    #[test]
    fn unterminated_rust_strings_run_to_the_end() {
        for opener in ["\"", "r\"", "r##\""] {
            let text = format!("{opener}open\nfn hidden() {{}} // text #");
            let hints = scan_as(FileType::Rust, &text);
            assert_eq!(
                hints.fragments(StringLiteral),
                ["open", "fn hidden() {} // text #"]
            );
            assert!(hints.fragments(Symbol).is_empty());
            assert!(hints.fragments(Comment).is_empty());
        }
    }

    #[test]
    fn rust_block_comments_nest() {
        for (comment, body) in [
            ("/* a /* b */ c */", " a /* b */ c "),
            ("/* a /* b /* c */ */ \" */", " a /* b /* c */ */ \" "),
            ("/*/**//**/*/", "/**//**/"),
            ("/*! src/**/foo.rs \" */", "! src/**/foo.rs \" "),
            ("/** /* // */ ' */", "* /* // */ ' "),
            ("/**/", ""),
            ("/***/", "*"),
            ("/****/", "**"),
            ("/*/ */", "/ "),
            ("/*/*/ */ */", "/*/ */ "),
            ("/* é/*é*/é */", " é/*é*/é "),
        ] {
            let text = format!("{comment} f(\"b\"); // note\nfn next() {{}}");
            let hints = scan_as(FileType::Rust, &text);
            assert_eq!(hints.fragments(Comment), [body, " note"], "{text}");
            assert_eq!(hints.fragments(StringLiteral), ["b"], "{text}");
            assert_eq!(hints.fragments(Symbol), ["next"], "{text}");
        }
    }

    #[test]
    fn rust_block_comments_nest_across_lines() {
        let hints = scan_as(
            FileType::Rust,
            "/*! first
            src/**/foo.rs /* open

            fn hidden() {} */ \"
            */ fn_call(\"/* text\", r\"*/\", '/'); // /* note
            fn visible() {}",
        );
        assert_eq!(
            hints.fragments(Comment),
            [
                "! first",
                "src/**/foo.rs /* open",
                "fn hidden() {} */ \"",
                "",
                " /* note"
            ]
        );
        assert_eq!(hints.fragments(StringLiteral), ["/* text", "*/", "/"]);
        assert_eq!(hints.fragments(Symbol), ["visible"]);
    }

    #[test]
    fn unterminated_rust_comments_run_to_the_end() {
        for opener in ["/*", "/*/", "/* /* */", "/* /*/ */", "/* \" /*"] {
            let text = format!("{opener}\nfn hidden() {{}} // \"text\"");
            let hints = scan_as(FileType::Rust, &text);
            let comments = hints.fragments(Comment);
            assert_eq!(comments.last(), Some(&"fn hidden() {} // \"text\""));
            assert!(hints.fragments(Symbol).is_empty(), "{opener}");
            assert!(hints.fragments(StringLiteral).is_empty(), "{opener}");
        }
    }

    #[test]
    fn other_languages_end_comments_at_the_first_closer() {
        for file_type in [FileType::JavaScript, FileType::Go, FileType::UnknownText] {
            let hints = scan_as(file_type, "/* a /* b */ c('d') /*/ e\n/* */ // f");
            assert_eq!(
                hints.fragments(Comment),
                [" a /* b ", "/ e", "/* ", " f"],
                "{file_type:?}"
            );
            assert_eq!(hints.fragments(StringLiteral), ["d"], "{file_type:?}");
        }
    }

    #[test]
    fn rust_hashes_do_not_open_comments() {
        for code in [
            "#![allow(dead_code)]",
            "#[derive(Debug)]",
            "let r#type = r#match;",
            "quote! { #name #(#items),* }",
        ] {
            let text = format!("{code} // note");
            let hints = scan_as(FileType::Rust, &text);
            assert_eq!(hints.fragments(Comment), [" note"], "{code}");
        }
    }

    #[test]
    fn rust_dashes_do_not_open_comments() {
        for code in [
            "x = y - --z + \"arg\";",
            "--\"arg\".len();",
            "clap!(-- \"arg\")",
            "clap!(a -- \"arg\" --)",
            "m!(a --- \"arg\" -- /**/)",
        ] {
            let text = format!("{code} // note");
            let hints = scan_as(FileType::Rust, &text);
            assert_eq!(hints.fragments(StringLiteral), ["arg"], "{code}");
            assert_eq!(hints.fragments(Comment).last(), Some(&" note"), "{code}");
        }
    }

    #[test]
    fn dashes_open_comments_only_in_unknown_text() {
        for (file_type, code) in [
            (FileType::Shell, "cargo run -- --flag \"arg\" #"),
            (FileType::JavaScript, "--n; f(\"arg\"); //"),
            (FileType::TypeScript, "return x - --y + \"arg\"; //"),
            (FileType::Go, "x = - --y + \"arg\" //"),
            (FileType::Python, "x = - --y + \"arg\" #"),
            (FileType::Toml, "-- \"arg\" #"),
            (FileType::Yaml, "run: test --name \"arg\" #"),
            (FileType::Json, "-- \"arg\" //"),
        ] {
            let text = format!("{code} note");
            let hints = scan_as(file_type, &text);
            assert_eq!(hints.fragments(StringLiteral), ["arg"], "{file_type:?}");
            assert_eq!(hints.fragments(Comment), [" note"], "{file_type:?}");
        }
        let hints = scan_as(FileType::Markdown, "Pass --name \"arg\" twice");
        assert_eq!(hints.fragments(StringLiteral), ["arg"]);
        assert!(hints.fragments(Comment).is_empty());
        // SQL, Lua and Haskell have no file type of their own.
        let text = "-- a\nx = 1 -- \"b\"\ny--z";
        for hints in [scan_as(FileType::UnknownText, text), Hints::scan(text)] {
            assert_eq!(hints.fragments(Comment), [" a", " \"b\""]);
            assert!(hints.fragments(StringLiteral).is_empty());
        }
    }

    #[test]
    fn slashes_open_comments_only_in_types_that_have_them() {
        let text = "twine check dist/* // \"a\"\nhttp://host/*.whl \"b\"\n*/ \"c\"";
        for file_type in [
            FileType::Python,
            FileType::Markdown,
            FileType::Toml,
            FileType::Yaml,
            FileType::Shell,
        ] {
            let hints = scan_as(file_type, text);
            assert!(hints.fragments(Comment).is_empty(), "{file_type:?}");
            assert_eq!(hints.fragments(StringLiteral), ["a", "b", "c"]);
        }
        for file_type in [
            FileType::Rust,
            FileType::JavaScript,
            FileType::TypeScript,
            FileType::Go,
            FileType::Json,
            FileType::UnknownText,
        ] {
            let hints = scan_as(file_type, "/* a\n*/ \"b\" // c");
            assert_eq!(hints.fragments(Comment), [" a", "", " c"], "{file_type:?}");
            assert_eq!(hints.fragments(StringLiteral), ["b"], "{file_type:?}");
        }
    }

    #[test]
    fn hashes_open_comments_only_where_the_language_allows() {
        use FileType::*;
        for (file_types, code, comments) in [
            (&[JavaScript, TypeScript][..], "this.#n = #n in", &[][..]),
            (&[JavaScript, TypeScript], "#n = 1; f()", &[]),
            (
                &[JavaScript, TypeScript],
                "#!/usr/bin/env node",
                &["!/usr/bin/env node"],
            ),
            (&[Go, Json, Rust], "# a #b #!c", &[]),
            (&[Python, Toml, UnknownText], "a# b", &[" b"]),
            (&[Python, Toml, Yaml, Shell], "#[a]", &["[a]"]),
            (&[Python, Toml, Yaml, Shell], "#include", &["include"]),
            (&[UnknownText], "#[a] #include", &[]),
            (&[Yaml, Shell], "# a", &[" a"]),
            (&[Yaml, Shell], "a #b", &["b"]),
            (&[Yaml, Shell], "a\t## b", &["# b"]),
            (&[Yaml, Shell], "a#b \\# 'c'#d", &[]),
            (&[Shell], "$# ${#a} ${a#b} ${a##*/} ${a/#b} $((2#1))", &[]),
            (&[Shell], "a;#b", &["b"]),
            (&[Shell], "(#b", &["b"]),
            (&[Yaml], "a;#b (#c", &[]),
            (&[Markdown], "# a", &[" a"]),
            (&[Markdown], "### a (#1)", &["## a (#1)"]),
            (&[Markdown], "#\ta", &["\ta"]),
            (&[Markdown], "#1 and #a, C# (#5802) # b", &[]),
            (&[Markdown], "####### a", &[]),
        ] {
            for &file_type in file_types {
                let hints = scan_as(file_type, code);
                assert_eq!(hints.fragments(Comment), comments, "{file_type:?} {code}");
                if comments.is_empty() {
                    // The rest of the line is still scanned.
                    let text = format!("{code} \"after\"");
                    let hints = scan_as(file_type, &text);
                    let last = hints.fragments(StringLiteral).last();
                    assert_eq!(last, Some(&"after"), "{file_type:?} {code}");
                }
            }
        }
    }

    #[test]
    fn rust_raw_identifiers_declare_their_bare_name() {
        for keyword in [
            "fn",
            "pub(crate) async fn",
            "struct",
            "enum",
            "union",
            "trait",
            "type",
            "impl",
            "macro_rules!",
        ] {
            for (name, symbol) in [
                ("r#type", "type"),
                ("r#é_1", "é_1"),
                ("r", "r"),
                ("r2", "r2"),
                ("bar", "bar"),
            ] {
                let text = format!("{keyword} {name} () {{}} // note");
                let hints = scan_as(FileType::Rust, &text);
                assert_eq!(hints.fragments(Symbol), [symbol], "{text}");
                assert_eq!(hints.fragments(Comment), [" note"], "{text}");
            }
        }
        // Elsewhere, the hash still ends the name and opens a comment.
        for file_type in [FileType::Python, FileType::UnknownText] {
            let hints = scan_as(file_type, "class r#type");
            assert_eq!(hints.fragments(Symbol), ["r"]);
            assert_eq!(hints.fragments(Comment), ["type"]);
        }
    }

    #[test]
    fn unterminated_rust_quotes_end_with_their_line() {
        for line in [
            "'", "x '", "b'", "''", "'''", "&'a", "'é", r"'\", r"'\'", r"'\\",
        ] {
            let text = format!("{line}\nfn next() {{}} // note");
            let hints = scan_as(FileType::Rust, &text);
            assert!(hints.fragments(StringLiteral).is_empty(), "{line}");
            assert_eq!(hints.fragments(Symbol), ["next"], "{line}");
            assert_eq!(hints.fragments(Comment), [" note"], "{line}");
        }
    }

    #[test]
    fn other_languages_keep_single_quoted_strings() {
        let text = "f('one', 'b') # note\nx = '''two\nthree'''\ndon't 'open # hidden";
        for file_type in [FileType::Python, FileType::Toml, FileType::UnknownText] {
            let hints = scan_as(file_type, text);
            assert_eq!(hints.fragments(StringLiteral), ["one", "b", "two", "three"]);
            assert_eq!(hints.fragments(Comment), [" note"]);
        }
    }

    #[test]
    fn declaration_hints_share_one_scanner_across_file_types() {
        let hints = Hints::scan(
            "pub(crate) async fn load_parts() {}\n\
            def 转换(x):\n\
            func (d *Driver) Store() {}\n\
            export interface Packet<T> {}\n\
            public abstract class Manager\n\
            module Scope\n\
            function (anonymous){}\n\
            #include \"defs.h\"\n\
            from loader import response",
        );
        assert_eq!(
            hints.fragments(Symbol),
            ["load_parts", "转换", "Store", "Packet", "Manager", "Scope"]
        );
        assert_eq!(
            hints.fragments(Import),
            ["#include \"defs.h\"", "from loader import response"]
        );
        assert_eq!(hints.fragments(StringLiteral), ["defs.h"]);
        assert!(hints.fragments(Comment).is_empty());
    }

    #[test]
    fn quotes_and_comments_are_mutually_exclusive() {
        let hints = Hints::scan(
            r####"send("https://host/path#fragment", 'a\"b') // "unused"
            /* first
            fn comment_only()
            */ let n = 0; -- details
            msg = """hello
            def inside_literal(x):
            goodbye""" # tail
            fn visible() {}
            value--;
            let raw = `raw
            class Hidden
            text`;"####,
        );
        assert_eq!(hints.fragments(Symbol), ["visible"]);
        assert_eq!(
            hints.fragments(Comment),
            [
                " \"unused\"",
                " first",
                "fn comment_only()",
                "",
                " details",
                " tail"
            ]
        );
        assert_eq!(
            hints.fragments(StringLiteral),
            [
                "https://host/path#fragment",
                "a\\\"b",
                "hello",
                "def inside_literal(x):",
                "goodbye",
                "raw",
                "class Hidden",
                "text"
            ]
        );
    }

    #[test]
    fn incomplete_input_can_resume_on_the_next_line() {
        let hints = Hints::scan("\"unterminated\\\nfn next() {}\n/* dangling");
        assert_eq!(hints.fragments(Symbol), ["next"]);
        assert_eq!(hints.fragments(Comment), [" dangling"]);
    }

    #[test]
    fn a_skipped_prefix_still_supplies_context_at_every_alignment() {
        for offset in 0..16 {
            let pad = "x".repeat(16 + offset);
            let text = format!(
                "α{pad}'s field // note\n{pad}--\n{pad} -- sql\n\
                 {pad}&val = \"響\"\n{pad}/* start\n{pad}*/fn hidden() {{}}\n\
                 pub\tfn\tvisible() {{}}\nfn=not_a_symbol name"
            );
            let hints = Hints::scan(&text);
            assert_eq!(hints.fragments(Symbol), ["visible"]);
            assert_eq!(hints.fragments(Comment), [" note", " sql", " start", &pad]);
            assert_eq!(hints.fragments(StringLiteral), ["響"]);
        }
    }
}
