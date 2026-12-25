//! Regex patterns generated from a syntax tree.

use std::fmt::Write;

use arbitrary::Arbitrary;

#[derive(Debug, Arbitrary)]
pub enum Node {
    Word(Vec<Letter>),
    Char(char),
    Escaped(char, Escape),
    Atom(Atom),
    Class(Vec<Item>, bool),
    Look(Look),
    SetFlags(Flags),
    Group(Group, Box<Node>),
    Repeat(Box<Node>, Repeat, bool),
    Concat(Vec<Node>),
    Alternate(Vec<Node>),
}

#[derive(Debug, Clone, Copy, Arbitrary)]
pub enum Letter {
    A,
    B,
    C,
    K,
    S,
    LongS,
    Sigma,
    Space,
    Hash,
}

#[derive(Debug, Clone, Copy, Arbitrary)]
pub enum Escape {
    Hex,
    HexBraced,
    Unicode,
    UnicodeBraced,
}

#[derive(Debug, Clone, Copy, Arbitrary)]
pub enum Atom {
    Dot,
    Digit,
    Word,
    NotSpace,
    Letter,
    Greek,
    Alpha,
    Intersection,
    Nothing,
    AsciiWord,
}

#[derive(Debug, Clone, Copy, Arbitrary)]
pub enum Item {
    Letter(Letter),
    Char(char),
    Range(char, u8),
}

#[derive(Debug, Clone, Copy, Arbitrary)]
pub enum Look {
    Start,
    End,
    Word,
    NotWord,
    TextStart,
    TextEnd,
    WordStart,
}

#[derive(Debug, Clone, Copy, Arbitrary)]
pub struct Flags {
    ignore_case: Option<bool>,
    multi_line: Option<bool>,
    dot_all: Option<bool>,
    extended: Option<bool>,
    swap_greed: Option<bool>,
}

#[derive(Debug, Clone, Copy, Arbitrary)]
pub enum Group {
    Plain,
    Capturing,
    Named,
    Flags(Flags),
}

#[derive(Debug, Clone, Copy, Arbitrary)]
pub enum Repeat {
    Any,
    Some,
    Optional,
    Exactly(u8),
    AtLeast(u8),
    Between(u8, u8),
}

impl Node {
    pub fn pattern(&self) -> String {
        let mut out = String::new();
        self.write(&mut out, &mut 0);
        out
    }

    fn write(&self, out: &mut String, names: &mut usize) {
        match self {
            Self::Word(letters) => out.extend(letters.iter().map(|letter| letter.char())),
            Self::Char(char_) => out.push_str(&regex_syntax::escape(&char_.to_string())),
            Self::Escaped(char_, escape) => {
                let code = *char_ as u32;
                let _ = match escape {
                    Escape::Hex if code <= 0xff => write!(out, r"\x{code:02x}"),
                    Escape::Unicode if code <= 0xffff => write!(out, r"\u{code:04X}"),
                    Escape::Hex | Escape::HexBraced => write!(out, r"\x{{{code:X}}}"),
                    Escape::Unicode | Escape::UnicodeBraced => write!(out, r"\u{{{code:x}}}"),
                };
            }
            Self::Atom(atom) => out.push_str(match atom {
                Atom::Dot => ".",
                Atom::Digit => r"\d",
                Atom::Word => r"\w",
                Atom::NotSpace => r"\S",
                Atom::Letter => r"\pL",
                Atom::Greek => r"\p{Greek}",
                Atom::Alpha => "[[:alpha:]]",
                Atom::Intersection => "[a-k&&[^b]]",
                Atom::Nothing => "[a&&b]",
                Atom::AsciiWord => r"(?-u:\w)",
            }),
            Self::Class(items, negated) => {
                if items.is_empty() {
                    return;
                }
                out.push_str(if *negated { "[^" } else { "[" });
                for item in items {
                    let mut push = |char_: char| {
                        out.push_str(&regex_syntax::escape(&char_.to_string()));
                    };
                    match *item {
                        Item::Letter(letter) => push(letter.char()),
                        Item::Char(char_) => push(char_),
                        Item::Range(start, width) => {
                            let end = char::from_u32(start as u32 + width as u32 % 16);
                            push(start);
                            out.push('-');
                            let end = end.unwrap_or(start).to_string();
                            out.push_str(&regex_syntax::escape(&end));
                        }
                    }
                }
                out.push(']');
            }
            Self::Look(look) => out.push_str(match look {
                Look::Start => "^",
                Look::End => "$",
                Look::Word => r"\b",
                Look::NotWord => r"\B",
                Look::TextStart => r"\A",
                Look::TextEnd => r"\z",
                Look::WordStart => r"\b{start}",
            }),
            Self::SetFlags(flags) => {
                if let Some(flags) = flags.text() {
                    let _ = write!(out, "(?{flags})");
                }
            }
            Self::Group(group, body) => {
                match group {
                    Group::Plain => out.push_str("(?:"),
                    Group::Capturing => out.push('('),
                    Group::Named => {
                        let _ = write!(out, "(?P<g{names}>");
                        *names += 1;
                    }
                    Group::Flags(flags) => {
                        let _ = write!(out, "(?{}:", flags.text().unwrap_or_default());
                    }
                }
                body.write(out, names);
                out.push(')');
            }
            Self::Repeat(body, repeat, lazy) => {
                // A quantifier after a word applies to its last letter.
                let bare = matches!(
                    **body,
                    Self::Word(_)
                        | Self::Char(_)
                        | Self::Escaped(..)
                        | Self::Atom(_)
                        | Self::Class(..)
                );
                if !bare {
                    out.push_str("(?:");
                }
                body.write(out, names);
                if !bare {
                    out.push(')');
                }
                let _ = match *repeat {
                    Repeat::Any => write!(out, "*"),
                    Repeat::Some => write!(out, "+"),
                    Repeat::Optional => write!(out, "?"),
                    Repeat::Exactly(n) => write!(out, "{{{}}}", n % 12),
                    Repeat::AtLeast(n) => write!(out, "{{{},}}", n % 12),
                    Repeat::Between(n, more) => {
                        write!(out, "{{{},{}}}", n % 12, n % 12 + more % 4)
                    }
                };
                if *lazy {
                    out.push('?');
                }
            }
            Self::Concat(parts) => {
                for part in parts {
                    if matches!(part, Self::Alternate(_)) {
                        out.push_str("(?:");
                        part.write(out, names);
                        out.push(')');
                    } else {
                        part.write(out, names);
                    }
                }
            }
            Self::Alternate(branches) => {
                for (i, branch) in branches.iter().enumerate() {
                    if i > 0 {
                        out.push('|');
                    }
                    branch.write(out, names);
                }
            }
        }
    }
}

impl Letter {
    fn char(self) -> char {
        match self {
            Self::A => 'a',
            Self::B => 'b',
            Self::C => 'C',
            Self::K => 'k',
            Self::S => 's',
            Self::LongS => 'ſ',
            Self::Sigma => 'σ',
            Self::Space => ' ',
            Self::Hash => '#',
        }
    }
}

impl Flags {
    fn text(self) -> Option<String> {
        let flags = [
            ('i', self.ignore_case),
            ('m', self.multi_line),
            ('s', self.dot_all),
            ('x', self.extended),
            ('U', self.swap_greed),
        ];
        let named = |wanted| {
            flags
                .iter()
                .filter(move |(_, set)| *set == Some(wanted))
                .map(|(name, _)| *name)
                .collect::<String>()
        };
        match (named(true), named(false)) {
            (on, off) if off.is_empty() => (!on.is_empty()).then_some(on),
            (on, off) => Some(format!("{on}-{off}")),
        }
    }
}
