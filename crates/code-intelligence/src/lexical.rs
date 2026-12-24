//! Lightweight, language-independent ranking hints. Only the content
//! analyzer determines which source tokens can be retrieved.

use repo_reaper_search_kernel::closing_quote;
use repo_reaper_types::DocumentField;

#[derive(Default)]
pub struct Hints<'a> {
    symbols: Vec<&'a str>,
    imports: Vec<&'a str>,
    comments: Vec<&'a str>,
    strings: Vec<&'a str>,
}

#[derive(Clone, Copy)]
enum Continued {
    Comment,
    String(u8, usize),
}

impl<'a> Hints<'a> {
    #[cfg_attr(feature="tracing", tracing::instrument(name="rr.syntax.hints", level="debug", skip_all, fields(bytes=text.len())))]
    pub fn scan(text: &'a str) -> Self {
        let mut hints = Self::default();
        let mut continued = None;
        for line in text.lines() {
            let line = line.trim_ascii_start();
            if line.is_empty() {
                continue;
            }
            if continued.is_none() {
                hints.declaration(line);
            }
            hints.scan_line(line, &mut continued);
        }
        hints
    }

    pub fn fragments(&self, field: DocumentField) -> &[&'a str] {
        match field {
            DocumentField::Symbol => &self.symbols,
            DocumentField::Import => &self.imports,
            DocumentField::Comment => &self.comments,
            DocumentField::StringLiteral => &self.strings,
            _ => &[],
        }
    }

    fn declaration(&mut self, line: &'a str) {
        let mut tail = line;
        while let Some((word, rest)) = tail.split_once([' ', '\t']) {
            tail = rest.trim_ascii_start();
            match word {
                "use" | "import" | "from" | "#include" | "require" => {
                    self.imports.push(line);
                }
                "pub" | "pub(crate)" | "async" | "unsafe" | "export" | "extern" | "public"
                | "static" | "protected" | "private" | "internal" | "abstract" | "default"
                | "final" | "override" => continue,
                "fn" | "func" | "def" | "fun" | "function" | "struct" | "class" | "interface"
                | "type" | "enum" | "trait" | "impl" | "protocol" | "record" | "module"
                | "object" | "macro_rules!" | "union" | "namespace" => {
                    if word == "func" && tail.starts_with('(') {
                        let Some((_, after)) = tail.split_once(')') else {
                            return;
                        };
                        tail = after.trim_ascii_start();
                    }
                    if tail.starts_with(['(', '{', '[']) {
                        return;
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

    fn scan_line(&mut self, line: &'a str, continued: &mut Option<Continued>) {
        let bytes = line.as_bytes();
        let mut cursor = 0;
        while cursor < bytes.len() {
            match *continued {
                Some(Continued::Comment) => {
                    let Some(end) = line[cursor..].find("*/") else {
                        self.comments.push(&line[cursor..]);
                        return;
                    };
                    self.comments.push(&line[cursor..cursor + end]);
                    cursor += end + 2;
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
                None => {
                    let b = bytes[cursor];
                    let next = bytes.get(cursor + 1).copied();
                    match (b, next) {
                        (b'/', Some(b'*')) => {
                            cursor += 2;
                            *continued = Some(Continued::Comment);
                        }
                        (b'-', Some(b'-'))
                            if cursor > 0 && !bytes[cursor - 1].is_ascii_whitespace() =>
                        {
                            cursor += 2
                        }
                        (b'/', Some(b'/')) | (b'-', Some(b'-')) => {
                            self.comments.push(&line[cursor + 2..]);
                            return;
                        }
                        (b'#', _)
                            if next != Some(b'[') && !bytes[cursor..].starts_with(b"#include") =>
                        {
                            self.comments.push(&line[cursor + 1..]);
                            return;
                        }
                        (b'\'', _) if cursor != 0 && bytes[cursor - 1].is_ascii_alphanumeric() => {
                            cursor += 1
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
        }
    }
}

#[cfg(test)]
mod tests {
    use repo_reaper_types::DocumentField::*;

    use super::Hints;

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
}
