//! Named palettes that map each part of ranked text to a style.
//!
//! `ansi` is the default and always built. It names the terminal's 16 palette
//! colors, so the terminal's own scheme picks the shades. The `themes` feature,
//! on by default, adds exact-color palettes. On a terminal that does not set
//! `COLORTERM` to `truecolor` or `24bit` they are drawn with the nearest of the
//! 256 indexed colors.

use std::io::{self, Write};

/// A foreground color.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Color {
    /// One of the terminal's 16 palette colors, numbered 0 through 15.
    Palette(u8),
    /// An exact color, given as `0xRRGGBB`.
    #[cfg_attr(
        not(feature = "themes"),
        allow(dead_code, reason = "only the themes feature builds exact colors")
    )]
    Rgb(u32),
}

/// How to draw one part of the output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Style {
    pub(crate) fg: Option<Color>,
    pub(crate) dim: bool,
    pub(crate) italic: bool,
}

impl Style {
    const fn fg(color: Color) -> Self {
        Self {
            fg: Some(color),
            dim: false,
            italic: false,
        }
    }

    #[cfg_attr(
        not(feature = "themes"),
        allow(dead_code, reason = "only the themes feature builds exact colors")
    )]
    const fn italic(self) -> Self {
        Self {
            italic: true,
            ..self
        }
    }

    pub(crate) const DIM: Self = Self {
        fg: None,
        dim: true,
        italic: false,
    };

    /// Whether the style changes anything, so it needs escape codes at all.
    pub(crate) fn is_plain(self) -> bool {
        self == Self::default()
    }

    /// Writes the SGR sequence that starts this style.
    pub(crate) fn start(self, out: &mut (impl Write + ?Sized), truecolor: bool) -> io::Result<()> {
        let mut params = Vec::with_capacity(3);
        if self.dim {
            params.push("2".to_string());
        }
        if self.italic {
            params.push("3".to_string());
        }
        match self.fg {
            Some(Color::Palette(n @ 0..8)) => params.push((30 + n).to_string()),
            Some(Color::Palette(n)) => params.push((90 + n % 8).to_string()),
            Some(Color::Rgb(rgb)) if truecolor => {
                let [_, r, g, b] = rgb.to_be_bytes();
                params.push(format!("38;2;{r};{g};{b}"));
            }
            Some(Color::Rgb(rgb)) => params.push(format!("38;5;{}", ansi256(rgb))),
            None => {}
        }
        write!(out, "\x1b[{}m", params.join(";"))
    }
}

/// The nearest xterm 256-color index, from the 6×6×6 cube or the gray ramp.
pub(crate) fn ansi256(rgb: u32) -> u8 {
    const LEVELS: [u8; 6] = [0, 95, 135, 175, 215, 255];
    let [_, r, g, b] = rgb.to_be_bytes();
    let step = |v: u8| match v {
        0..48 => 0,
        48..115 => 1,
        _ => (v - 35) / 40,
    };
    let distance = |(x, y, z): (u8, u8, u8)| {
        [(r, x), (g, y), (b, z)]
            .iter()
            .map(|&(a, b)| (i32::from(a) - i32::from(b)).pow(2))
            .sum::<i32>()
    };
    let (ri, gi, bi) = (step(r), step(g), step(b));
    let cube = 16 + 36 * ri + 6 * gi + bi;
    let cube_rgb = (
        LEVELS[ri as usize],
        LEVELS[gi as usize],
        LEVELS[bi as usize],
    );
    let average = ((u16::from(r) + u16::from(g) + u16::from(b)) / 3) as u8;
    let gray_step = if average > 238 {
        23
    } else {
        average.saturating_sub(3) / 10
    };
    let gray_value = 8 + 10 * gray_step;
    if distance((gray_value, gray_value, gray_value)) < distance(cube_rgb) {
        232 + gray_step
    } else {
        cube
    }
}

/// The style of each part of ranked text.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Theme {
    /// The name `--theme` and `RR_THEME` accept.
    pub(crate) name: &'static str,
    pub(crate) path: Style,
    pub(crate) range: Style,
    pub(crate) attribute: Style,
    pub(crate) comment: Style,
    pub(crate) constant: Style,
    pub(crate) function: Style,
    pub(crate) keyword: Style,
    pub(crate) string: Style,
    pub(crate) r#type: Style,
}

/// The default: the terminal's own palette, readable on light and dark backgrounds.
pub(crate) static ANSI: Theme = Theme {
    name: "ansi",
    path: Style::fg(Color::Palette(5)),
    range: Style::fg(Color::Palette(2)),
    attribute: Style::fg(Color::Palette(6)),
    comment: Style::DIM,
    constant: Style::fg(Color::Palette(6)),
    function: Style::fg(Color::Palette(4)),
    keyword: Style::fg(Color::Palette(5)),
    string: Style::fg(Color::Palette(2)),
    r#type: Style::fg(Color::Palette(3)),
};

#[cfg(feature = "themes")]
mod palettes {
    use super::{Color, Style, Theme};

    const fn fg(rgb: u32) -> Style {
        Style::fg(Color::Rgb(rgb))
    }

    /// Builds a theme from exact colors. The line range shares the comment
    /// color, and comments are italic.
    #[allow(clippy::too_many_arguments)]
    const fn rgb(
        name: &'static str,
        path: u32,
        comment: u32,
        keyword: u32,
        string: u32,
        constant: u32,
        function: u32,
        r#type: u32,
        attribute: u32,
    ) -> Theme {
        Theme {
            name,
            path: fg(path),
            range: fg(comment),
            attribute: fg(attribute),
            comment: fg(comment).italic(),
            constant: fg(constant),
            function: fg(function),
            keyword: fg(keyword),
            string: fg(string),
            r#type: fg(r#type),
        }
    }

    // Colors come from each project's published palette.
    #[rustfmt::skip]
    pub(super) static ALL: [Theme; 11] = [
        //   name                path      comment   keyword   string    constant  function  type      attribute
        rgb("catppuccin-latte", 0x209fb5, 0x7c7f93, 0x8839ef, 0x40a02b, 0xfe640b, 0x1e66f5, 0xdf8e1d, 0x179299),
        rgb("catppuccin-mocha", 0x74c7ec, 0x9399b2, 0xcba6f7, 0xa6e3a1, 0xfab387, 0x89b4fa, 0xf9e2af, 0x94e2d5),
        rgb("dracula",          0x8be9fd, 0x6272a4, 0xff79c6, 0xf1fa8c, 0xbd93f9, 0x50fa7b, 0x8be9fd, 0x50fa7b),
        rgb("github-light",     0x0550ae, 0x6e7781, 0xcf222e, 0x0a3069, 0x0550ae, 0x8250df, 0x953800, 0x116329),
        rgb("gruvbox-dark",     0x83a598, 0x928374, 0xfb4934, 0xb8bb26, 0xd3869b, 0x8ec07c, 0xfabd2f, 0xfe8019),
        rgb("gruvbox-light",    0x076678, 0x928374, 0x9d0006, 0x79740e, 0x8f3f71, 0x427b58, 0xb57614, 0xaf3a03),
        rgb("nord",             0x88c0d0, 0x616e88, 0x81a1c1, 0xa3be8c, 0xb48ead, 0x88c0d0, 0x8fbcbb, 0xd08770),
        rgb("one-dark",         0x56b6c2, 0x5c6370, 0xc678dd, 0x98c379, 0xd19a66, 0x61afef, 0xe5c07b, 0xe06c75),
        rgb("solarized-dark",   0x268bd2, 0x586e75, 0x859900, 0x2aa198, 0xd33682, 0x268bd2, 0xb58900, 0xcb4b16),
        rgb("solarized-light",  0x268bd2, 0x93a1a1, 0x859900, 0x2aa198, 0xd33682, 0x268bd2, 0xb58900, 0xcb4b16),
        rgb("tokyo-night",      0x7dcfff, 0x565f89, 0xbb9af7, 0x9ece6a, 0xff9e64, 0x7aa2f7, 0x2ac3de, 0xe0af68),
    ];
}

/// Every built theme, `ansi` first and the rest by name.
pub(crate) fn all() -> impl Iterator<Item = &'static Theme> {
    #[cfg(feature = "themes")]
    let extra = palettes::ALL.iter();
    #[cfg(not(feature = "themes"))]
    let extra = std::iter::empty();
    std::iter::once(&ANSI).chain(extra)
}

/// Parses `--theme` and `RR_THEME`, listing the choices when the name is unknown.
pub(crate) fn parse(name: &str) -> Result<&'static Theme, String> {
    all().find(|theme| theme.name == name).ok_or_else(|| {
        let choices: Vec<_> = all().map(|theme| theme.name).collect();
        format!(
            "unknown theme {name:?}; choose {}, or see --list-themes",
            choices.join(", ")
        )
    })
}

#[cfg(test)]
mod tests {
    use super::{ANSI, Color, Style, all, ansi256, parse};

    #[test]
    fn every_theme_parses_by_its_name_and_names_are_unique_and_sorted() {
        let names: Vec<_> = all().map(|theme| theme.name).collect();
        assert_eq!(names[0], "ansi");
        assert!(names[1..].is_sorted(), "{names:?}");
        for theme in all() {
            assert!(std::ptr::eq(parse(theme.name).unwrap(), theme));
        }
        let error = parse("missing").unwrap_err();
        assert!(
            error.contains("ansi") && error.contains("--list-themes"),
            "{error}"
        );
    }

    #[test]
    fn every_theme_styles_every_part() {
        for theme in all() {
            let parts = [
                theme.path,
                theme.range,
                theme.attribute,
                theme.comment,
                theme.constant,
                theme.function,
                theme.keyword,
                theme.string,
                theme.r#type,
            ];
            assert!(
                parts.iter().all(|style| !style.is_plain()),
                "{}",
                theme.name
            );
            assert_ne!(theme.keyword, theme.string, "{}", theme.name);
            assert_ne!(theme.comment, theme.function, "{}", theme.name);
        }
    }

    #[test]
    fn ansi_uses_only_the_terminal_palette() {
        for style in [ANSI.path, ANSI.keyword, ANSI.string, ANSI.r#type] {
            assert!(matches!(style.fg, Some(Color::Palette(0..16))), "{style:?}");
        }
    }

    #[test]
    fn styles_write_palette_true_and_indexed_colors() {
        let sgr = |style: Style, truecolor| {
            let mut out = Vec::new();
            style.start(&mut out, truecolor).unwrap();
            String::from_utf8(out).unwrap()
        };
        assert_eq!(sgr(Style::fg(Color::Palette(5)), false), "\x1b[35m");
        assert_eq!(sgr(Style::fg(Color::Palette(13)), false), "\x1b[95m");
        assert_eq!(sgr(Style::DIM, true), "\x1b[2m");
        let comment = Style::fg(Color::Rgb(0x6272a4)).italic();
        assert_eq!(sgr(comment, true), "\x1b[3;38;2;98;114;164m");
        assert_eq!(sgr(comment, false), "\x1b[3;38;5;61m");
    }

    #[test]
    fn indexed_colors_are_exact_for_cube_and_gray_ramp_colors() {
        assert_eq!(ansi256(0x000000), 16);
        assert_eq!(ansi256(0xff0000), 196);
        assert_eq!(ansi256(0x5f87af), 67);
        assert_eq!(ansi256(0xffffff), 231);
        assert_eq!(ansi256(0x808080), 244);
        assert_eq!(ansi256(0xeeeeee), 255);
    }
}
