//! Static signals that favor hand-written, central files over generated or bundled ones.
//!
//! ```
//! use std::path::Path;
//!
//! use repo_reaper_documents::quality::{DocumentRole, StaticQualitySignals};
//!
//! let signals = StaticQualitySignals::analyze(Path::new("docs/guide.md"), "# Guide\n", 8);
//! assert_eq!(signals.role, DocumentRole::Documentation);
//! assert_eq!(signals.prior_score(), 0.10);
//! ```

use std::{
    collections::HashMap,
    path::{Component, Path},
};

use repo_reaper_text_kernel::{dotted_version, header_marker, line_body_end};

/// Match str::lines, including a lone CR at EOF and CRLF empty lines.
fn source_lines(content: &str) -> impl Iterator<Item = &str> {
    let mut next = 0;
    let mut breaks = memchr::memchr_iter(b'\n', content.as_bytes());
    std::iter::from_fn(move || {
        if next == content.len() {
            return None;
        }
        let start = next;
        let stop = breaks.next().unwrap_or(content.len());
        let (end, following) = line_body_end(content.as_bytes(), start, stop);
        next = following;
        Some(&content[start..end])
    })
}

/// Query-independent evidence about how useful a file is likely to be as a result.
///
/// All signals are heuristics over the path and text. No language is parsed. Paths are matched
/// without regard to ASCII case, except for the suffixes in names such as `ParserTest`. `\` counts
/// as a separator on every platform, but `file_depth` follows the platform's own rules.
///
/// ```
/// use std::path::Path;
///
/// use repo_reaper_documents::StaticQualitySignals;
///
/// let source = "pub mod search;\npub struct Engine;\n";
/// let library = StaticQualitySignals::analyze(Path::new("src/lib.rs"), source, 35);
/// assert!(library.entry_point && library.public_entry_point);
///
/// let bundled = StaticQualitySignals::analyze(Path::new("vendor/x/lib.rs"), source, 35);
/// assert!(bundled.vendor);
/// assert!(library.prior_score() > bundled.prior_score());
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub struct StaticQualitySignals {
    /// Kind of content, judged from the path. Does not affect the prior.
    #[serde(default)]
    pub role: DocumentRole,
    /// Directories above the file: 0 for `a.rs`, 1 for `src/a.rs`.
    pub file_depth: usize,
    /// Size passed by the caller, which can differ from the length of the analyzed text.
    pub file_size_bytes: u64,
    /// The path or one of the first 8 lines marks the file as generated, or the text exceeds 16 KiB
    /// with no line break in its first 8 KiB.
    pub generated: bool,
    /// The file is under a dependency or build output directory such as `vendor` or `target`, or has
    /// a dotted version in its name under `static`, `assets` or `public`.
    pub vendor: bool,
    /// The file name or a directory follows a test naming convention.
    pub test: bool,
    /// The file name without its extension is `main`, `lib`, `mod` or `index`.
    pub entry_point: bool,
    /// The file is named `readme` or `readme.md`.
    pub readme: bool,
    /// The name looks like configuration: a known extension such as `toml`, a dotfile, a build file
    /// or `readme.md`.
    pub config_or_manifest: bool,
    /// One of the first 80 lines starts with a public declaration or a `main` function, such as
    /// `pub struct`, `export` or `def main`.
    pub public_entry_point: bool,
    /// Lines in the whole text that start like an import or module declaration.
    pub reference_count: usize,
}

/// What kind of content a file holds, as judged from its path alone.
///
/// When several match, the order is `History`, `Resource`, `Documentation`, `Example`, then `Source`.
/// Being a test is a separate flag, [`StaticQualitySignals::test`].
///
/// ```
/// use std::path::Path;
///
/// use repo_reaper_documents::{DocumentRole, StaticQualitySignals};
///
/// let role = |path: &str| StaticQualitySignals::analyze(Path::new(path), "", 0).role;
/// assert_eq!(role("src/parser.rs"), DocumentRole::Source);
/// assert_eq!(role("examples/parse.rs"), DocumentRole::Example);
/// assert_eq!(role("docs/examples/parse.rs"), DocumentRole::Documentation);
/// assert_eq!(role("docs/CHANGELOG.md"), DocumentRole::History);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum DocumentRole {
    /// Anything no other role claims, including tests and configuration.
    #[default]
    Source,
    /// Prose formats, readmes and files under directories such as `docs`.
    Documentation,
    /// Changelogs and issue templates.
    History,
    /// Files under directories such as `examples`, `samples` or `benchmarks`.
    Example,
    /// Translations, lock files and source maps.
    Resource,
}

impl StaticQualitySignals {
    /// Upper bound with every positive flag, a shallow path and twelve
    /// references. The exhaustive test checks all floating-point buckets.
    pub const MAX_PRIOR: f64 = 1.10;

    /// Computes the signals for one file.
    ///
    /// Only `path` and `content` are inspected, never the filesystem. `file_size_bytes` is stored as
    /// given, so callers without the text can pass `""` and still get the path signals. The scan is
    /// linear in `content`.
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_documents::StaticQualitySignals;
    ///
    /// let signals = StaticQualitySignals::analyze(
    ///     Path::new("tests/api/client.rs"),
    ///     "// Code generated by a tool. DO NOT EDIT.\nuse std::io;\n",
    ///     55,
    /// );
    /// assert!(signals.generated && signals.test);
    /// assert_eq!(signals.file_depth, 2);
    /// assert_eq!(signals.reference_count, 1);
    /// ```
    pub fn analyze(path: &Path, content: &str, file_size_bytes: u64) -> Self {
        Self::analyze_with(path, content, file_size_bytes, |_| {})
    }

    /// Also visit each source line without its initial ASCII whitespace.
    /// The lexical analyzer can reuse the line boundaries for its hints.
    ///
    /// `visit` sees every line in order, blank ones included, without its line ending. The
    /// result is the same as [`analyze`](Self::analyze).
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use repo_reaper_documents::StaticQualitySignals;
    ///
    /// let mut lines = Vec::new();
    /// let signals = StaticQualitySignals::analyze_with(
    ///     Path::new("src/app.py"),
    ///     "import os\n\n    return 1\n",
    ///     24,
    ///     |line| lines.push(line),
    /// );
    /// assert_eq!(lines, ["import os", "", "return 1"]);
    /// assert_eq!(signals.reference_count, 1);
    /// ```
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "rr.document.quality",
            level = "trace",
            skip_all,
            fields(file_size_bytes = file_size_bytes)
        )
    )]
    pub fn analyze_with<'a>(
        path: &Path,
        content: &'a str,
        file_size_bytes: u64,
        mut visit: impl FnMut(&'a str),
    ) -> Self {
        let mut normalized_path = path.to_string_lossy();
        if normalized_path.bytes().any(|c| c.is_ascii_uppercase()) {
            normalized_path.to_mut().make_ascii_lowercase();
        }
        if normalized_path.contains('\\') {
            normalized_path = normalized_path.replace('\\', "/").into();
        }
        let file_name = normalized_path.rsplit('/').next().unwrap_or_default();
        let original_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        let file_depth = path
            .components()
            .filter(|component| matches!(component, Component::Normal(_)))
            .count()
            .saturating_sub(1);
        let Classification {
            test,
            role,
            vendor,
            mut generated,
            config_or_manifest,
            entry_point,
        } = classify(&normalized_path, file_name, original_name);
        generated |= content.len() > 16384 && !content.as_bytes()[..8192].contains(&b'\n');
        let readme = file_name == "readme.md" || file_name == "readme";
        let mut public_entry_point = false;
        let mut reference_count = 0;
        for (number, line) in source_lines(content).enumerate() {
            let ascii = line.trim_ascii_start();
            visit(ascii);
            // trim_ascii_start leaves vertical tab and non-ASCII whitespace.
            let trimmed = match ascii.as_bytes().first() {
                Some(11 | 128..=255) => ascii.trim_start(),
                _ => ascii,
            };
            if number < 8 && !generated {
                generated = generation_notice(trimmed);
            }
            if number < 80 && !public_entry_point {
                public_entry_point = public_declaration(trimmed);
            }
            reference_count += usize::from(reference(trimmed));
        }

        Self {
            role,
            file_depth,
            file_size_bytes,
            generated,
            vendor,
            test,
            entry_point,
            readme,
            config_or_manifest,
            public_entry_point,
            reference_count,
        }
    }

    /// Returns the static ranking bonus or penalty, to be added to a document's query score.
    ///
    /// It can be negative and never exceeds [`MAX_PRIOR`](Self::MAX_PRIOR). It is the sum of the
    /// contributions from [`visit_prior`](Self::visit_prior).
    ///
    /// ```
    /// use repo_reaper_documents::StaticQualitySignals;
    ///
    /// let shallow = StaticQualitySignals { file_depth: 1, ..Default::default() };
    /// assert_eq!(shallow.prior_score(), 0.10);
    ///
    /// let generated = StaticQualitySignals { generated: true, ..shallow };
    /// assert!((generated.prior_score() + 0.45).abs() < 1e-9);
    /// ```
    #[inline]
    pub fn prior_score(&self) -> f64 {
        let mut score = 0.0;
        self.visit_prior(|_, _, value| score += value);
        score
    }

    /// The same contributions drive ranking and score explanations, in order.
    ///
    /// `emit` receives the signal name, its raw value (1.0 or 0.0 for flags) and its weighted
    /// contribution. Inactive signals are emitted too, with a contribution of 0.0. The role is
    /// not part of the prior.
    ///
    /// ```
    /// use repo_reaper_documents::StaticQualitySignals;
    ///
    /// let signals = StaticQualitySignals { vendor: true, file_depth: 3, ..Default::default() };
    /// let mut active = Vec::new();
    /// signals.visit_prior(|name, value, contribution| {
    ///     if value != 0.0 {
    ///         active.push((name, value, contribution));
    ///     }
    /// });
    /// assert_eq!(active, [("vendor", 1.0, -0.45), ("file_depth", 3.0, 0.0)]);
    /// ```
    #[inline]
    pub fn visit_prior(&self, mut emit: impl FnMut(&'static str, f64, f64)) {
        let mut flag = |name, active: bool, weight| {
            emit(name, f64::from(active), if active { weight } else { 0.0 });
        };
        flag("generated", self.generated, -0.55);
        flag("vendor", self.vendor, -0.45);
        flag("test", self.test, -0.08);
        flag("entry_point", self.entry_point, 0.28);
        flag("readme", self.readme, 0.22);
        flag("config_or_manifest", self.config_or_manifest, 0.20);
        flag("public_entry_point", self.public_entry_point, 0.12);
        emit(
            "file_depth",
            self.file_depth as f64,
            match self.file_depth {
                0 | 1 => 0.10,
                2 => 0.04,
                3..=5 => 0.0,
                _ => -0.08,
            },
        );
        emit(
            "file_size_bytes",
            self.file_size_bytes as f64,
            match self.file_size_bytes {
                750_001.. => -0.18,
                250_001.. => -0.08,
                _ => 0.0,
            },
        );
        emit(
            "reference_count",
            self.reference_count as f64,
            self.reference_count.min(12) as f64 * 0.015,
        );
    }

    /// Returns the raw signals by name, plus the combined score as `static_prior_score`.
    ///
    /// Flags are 1.0 or 0.0. The role is not included.
    ///
    /// ```
    /// use repo_reaper_documents::StaticQualitySignals;
    ///
    /// let signals = StaticQualitySignals { readme: true, file_depth: 4, ..Default::default() };
    /// let features = signals.features();
    /// assert_eq!(features["readme"], 1.0);
    /// assert_eq!(features["file_depth"], 4.0);
    /// assert_eq!(features["vendor"], 0.0);
    /// assert_eq!(features["static_prior_score"], 0.22);
    /// ```
    pub fn features(&self) -> HashMap<&'static str, f64> {
        HashMap::from([
            ("file_depth", self.file_depth as f64),
            ("file_size_bytes", self.file_size_bytes as f64),
            ("generated", bool_feature(self.generated)),
            ("vendor", bool_feature(self.vendor)),
            ("test", bool_feature(self.test)),
            ("entry_point", bool_feature(self.entry_point)),
            ("readme", bool_feature(self.readme)),
            ("config_or_manifest", bool_feature(self.config_or_manifest)),
            ("public_entry_point", bool_feature(self.public_entry_point)),
            ("reference_count", self.reference_count as f64),
            ("static_prior_score", self.prior_score()),
        ])
    }
}

fn bool_feature(value: bool) -> f64 {
    if value { 1.0 } else { 0.0 }
}

/// Inspect a bounded header prefix. A variable, import or sentence
/// mentioning generated data is not a notice about the file itself.
fn generation_notice(line: &str) -> bool {
    let header = line[..line.floor_char_boundary(256)]
        .trim_start_matches([
            '/', '*', '#', '!', '<', '-', ';', '%', ' ', '\t', '\u{feff}',
        ])
        .as_bytes();
    let matches = |key: &[u8]| header_marker(header, key);
    match header.first().map(u8::to_ascii_lowercase) {
        Some(b'@') => matches(b"@generated"),
        Some(b'a') => {
            matches(b"auto-generated")
                || matches(b"autogenerated")
                || matches(b"automatically generated")
        }
        Some(b'c') => matches(b"code generated"),
        Some(b'd') => matches(b"do not edit"),
        Some(b'g') => matches(b"generated by") || matches(b"generated from"),
        Some(b't') => {
            matches(b"this file is generated")
                || matches(b"this file was generated")
                || matches(b"this file is auto-generated")
                || matches(b"this file is automatically generated")
        }
        _ => false,
    }
}

struct Classification {
    test: bool,
    role: DocumentRole,
    generated: bool,
    vendor: bool,
    config_or_manifest: bool,
    entry_point: bool,
}

fn classify(path: &str, name: &str, original: &str) -> Classification {
    let mut generated =
        name.contains(".min.") || name.contains(".generated.") || name.contains(".pb.");
    let mut vendor = false;
    let (stem, suffix) = name.rsplit_once('.').unwrap_or((name, ""));
    let original_stem = original.rsplit_once('.').map_or(original, |(stem, _)| stem);
    let mut test = stem.starts_with("test_")
        || matches!(
            stem.rsplit(['_', '.', '-']).next(),
            Some("test" | "tests" | "spec" | "specs")
        )
        || original_stem.ends_with("Test")
        || original_stem.ends_with("Tests");
    let mut resource = matches!(suffix, "po" | "pot" | "xlf" | "xliff" | "lock" | "map");
    test |= suffix == "feature";
    let mut docs = stem == "readme"
        || matches!(
            suffix,
            "rst" | "md" | "mdx" | "adoc" | "txt" | "html" | "markdown"
        );
    let mut example = false;
    for component in path.rsplit('/').skip(1) {
        match component {
            "vendor" | "node_modules" | "third_party" | "third-party" | "target" | "dist"
            | "build" => vendor = true,
            "static" | "assets" | "public" => {
                vendor |= stem.rsplit_once(['-', '_']).is_some_and(|(name, value)| {
                    !name.is_empty()
                        && dotted_version(value.strip_prefix('v').unwrap_or(value).as_bytes())
                });
            }
            "gen" | "generated" => generated = true,
            "tests" | "test" | "testing" | "__tests__" | "spec" | "specs" | "fixtures"
            | "testdata" => test = true,
            "i18n" | "l10n" | "locale" | "locales" | "translations" => resource = true,
            "docs" | "doc" | "documentation" | "website" => docs = true,
            "example" | "examples" | "demos" | "samples" | "benchmarks" => example = true,
            _ => {}
        }
    }
    let role = if name.starts_with("changelog")
        || name.starts_with("changes")
        || path.contains("issue_template")
    {
        DocumentRole::History
    } else if resource {
        DocumentRole::Resource
    } else if docs {
        DocumentRole::Documentation
    } else if example {
        DocumentRole::Example
    } else {
        DocumentRole::Source
    };
    Classification {
        test,
        role,
        generated,
        vendor,
        entry_point: stem.len() < name.len() && matches!(stem, "main" | "lib" | "mod" | "index"),
        config_or_manifest: matches!(name, "dockerfile" | "makefile" | "justfile" | "readme.md")
            || matches!(
                suffix,
                "yaml" | "yml" | "toml" | "json" | "conf" | "cfg" | "ini"
            )
            || name.starts_with('.')
            || name.contains(".config."),
    }
}

fn public_declaration(line: &str) -> bool {
    match line.as_bytes().first() {
        Some(b'p') => {
            line.starts_with("pub fn main")
                || line.starts_with("pub mod ")
                || line.starts_with("pub struct ")
                || line.starts_with("pub enum ")
        }
        Some(b'f') => line.starts_with("fn main"),
        Some(b'e') => line.starts_with("export "),
        Some(b'd') => line.starts_with("def main"),
        _ => false,
    }
}

fn reference(line: &str) -> bool {
    match line.as_bytes().first() {
        Some(b'u') => line.starts_with("use "),
        Some(b'p') => line.starts_with("pub use ") || line.starts_with("pub mod "),
        Some(b'm') => line.starts_with("mod "),
        Some(b'i') => line.starts_with("import "),
        Some(b'f') => line.starts_with("from "),
        Some(b'#') => line.starts_with("#include "),
        Some(b'r') => line.starts_with("require("),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::StaticQualitySignals;

    #[test]
    fn prior_bound_covers_every_score_bucket() {
        let mut maximum = f64::NEG_INFINITY;
        for flags in 0..128 {
            for depth in [0, 1, 2, 3, 5, 6, usize::MAX] {
                for bytes in [0, 250_000, 250_001, 750_000, 750_001, u64::MAX] {
                    for references in (0..=13).chain([usize::MAX]) {
                        let quality = StaticQualitySignals {
                            generated: flags & 1 != 0,
                            vendor: flags & 2 != 0,
                            test: flags & 4 != 0,
                            entry_point: flags & 8 != 0,
                            readme: flags & 16 != 0,
                            config_or_manifest: flags & 32 != 0,
                            public_entry_point: flags & 64 != 0,
                            file_depth: depth,
                            file_size_bytes: bytes,
                            reference_count: references,
                            ..Default::default()
                        };
                        let prior = quality.prior_score();
                        assert!(prior <= StaticQualitySignals::MAX_PRIOR);
                        maximum = maximum.max(prior);
                    }
                }
            }
        }
        assert!(StaticQualitySignals::MAX_PRIOR - maximum <= f64::EPSILON);
    }

    #[test]
    fn line_boundaries_preserve_lone_cr_and_empty_lines() {
        for text in [
            "",
            "\n",
            "\r",
            "\r\n",
            "\n\r",
            "a\r\r\n\n界\r\nβ\r",
            "b\n\n",
        ] {
            assert!(super::source_lines(text).eq(text.lines()), "{text:?}");
        }
    }

    quickcheck::quickcheck! {
        fn shared_lines_preserve_both_whitespace_rules(parts: Vec<String>, seed: u8) -> bool {
            let prefixes = ["", "\u{000b}", " \t", " \u{2002}", "\r\u{000b}\t", "\u{3000}"];
            let mut text = String::new();
            for (i, part) in parts.iter().enumerate() {
                text.push_str(prefixes[(i + usize::from(seed)) % prefixes.len()]);
                text.push_str(part);
                text.push_str(["\r\n", "\n", "\r", ""][i % 4]);
            }
            let mut hints = Vec::new();
            let signals = StaticQualitySignals::analyze_with(
                Path::new("src/main.src"), &text, text.len() as u64, |line| hints.push(line)
            );
            let lines = text.lines().map(str::trim_start);
            hints.into_iter().eq(text.lines().map(str::trim_ascii_start))
                && signals.reference_count == lines.clone().filter(|line| super::reference(line)).count()
                && signals.public_entry_point == lines.clone().take(80).any(super::public_declaration)
                && signals.generated == ((text.len() > 16384 && !text.as_bytes()[..8192].contains(&b'\n'))
                    || lines.take(8).any(super::generation_notice))
        }
    }

    #[test]
    fn releases_are_vendor_hints_only_in_asset_directories() {
        let is_vendor = |path: &str| StaticQualitySignals::analyze(Path::new(path), "", 0).vendor;
        for path in [
            "docs/static/widget-1.7.js",
            "public/Lib_v2.3.1.css",
            "ui/ASSETS/tool-V10.0.bin",
            "third-party/client.src",
        ] {
            assert!(is_vendor(path), "{path}");
        }
        for path in [
            "src/widget-1.7.js",
            "static/widget-1.js",
            "public/report-2.0-beta.src",
            "assets/chart-1..2.js",
            "static/my-widget.js",
            "static/-2.0.src",
        ] {
            assert!(!is_vendor(path), "{path}");
        }
    }

    #[test]
    fn configuration_hints_respect_filename_boundaries() {
        let config =
            |path: &str| StaticQualitySignals::analyze(Path::new(path), "", 0).config_or_manifest;
        for path in [
            "client.INI",
            "service.conf",
            "app.cfg",
            "build.config.zz",
            ".style.dist.abc",
            ".editorconfig",
            "pkg/.env.local",
            "package.json",
        ] {
            assert!(config(path), "{path}");
        }
        for path in [
            "config.zz",
            "reconfig.zz",
            "configuration/bar.abc",
            "x.dist.txt",
            "data.conflict",
        ] {
            assert!(!config(path), "{path}");
        }
    }

    #[test]
    fn only_header_notices_and_generated_paths_trigger_the_penalty() {
        let flags = |path: &str, text: &str| {
            StaticQualitySignals::analyze(Path::new(path), text, text.len() as u64)
        };
        for marker in [
            "// Code generated by a tool. DO NOT EDIT.",
            "# This file is automatically generated.",
            "/* @generated */",
            "<!-- GENERATED FROM schema -->",
            "\u{feff}-- Auto-generated",
            "/// <auto-generated/>",
        ] {
            let line8 = format!("{}{marker}", "\n".repeat(7));
            assert!(flags("src/name.zz", &line8).generated, "{marker}");
            assert!(!flags("src/name.zz", &format!("\n{line8}")).generated);
        }
        for source in [
            "from generated import client",
            "// Parse the generated data",
            "fn generated_by() {}",
            "@GeneratedValue",
            "@generated_thing",
            "// Generated bystanders",
            "// generated byλ",
            "do not editor",
        ] {
            assert!(!flags("src/name.zz", source).generated, "{source}");
        }
        for path in ["out/Widget.generated.cs", "src/gen/client.java", "a.pb.h"] {
            assert!(flags(path, "").generated);
        }
        assert!(!flags("src/build", "").vendor);
        assert!(flags("src/BUILD/foo", "").vendor);
        assert!(!flags("src/builders/foo", "").vendor);
    }

    #[test]
    fn reference_count_keeps_scanning_past_the_declaration_header() {
        let content = format!("{}pub mod late;\nimport x", "x\n".repeat(80));
        let flags = StaticQualitySignals::analyze(Path::new("src/entry"), &content, 0);
        assert_eq!(flags.reference_count, 2);
        assert!(!flags.public_entry_point);
    }

    #[test]
    fn classifies_roles_without_requiring_a_specific_language() {
        use super::DocumentRole::*;
        let signals = |name: &str| StaticQualitySignals::analyze(Path::new(name), "", 0);
        for path in [
            "tests/routes.r",
            "feature.spec.vue",
            "src/ParserTest.kt",
            "spec/user_spec.rb",
            "test_api.pl",
        ] {
            assert!(signals(path).test, "{path}");
        }
        for path in [
            "latest.c",
            "contest.rs",
            "request.unknown",
            "attest.py",
            "testsuite.rb",
        ] {
            assert!(!signals(path).test, "{path}");
        }
        assert_eq!(signals("src/contest.rs").role, Source);
        assert_eq!(signals("docs/intro.any").role, Documentation);
        assert_eq!(signals(r"lib\Examples\routes.cs").role, Example);
        assert_eq!(signals("CHANGELOG.md").role, History);
    }

    #[test]
    fn every_flag_combination_matches_the_explanation_bit_for_bit() {
        for mask in 0u8..128 {
            for file_size_bytes in [0, 250_000, 250_001, 750_000, 750_001, u64::MAX] {
                let signal = StaticQualitySignals {
                    generated: mask & 1 != 0,
                    vendor: mask & 2 != 0,
                    test: mask & 4 != 0,
                    entry_point: mask & 8 != 0,
                    readme: mask & 16 != 0,
                    config_or_manifest: mask & 32 != 0,
                    public_entry_point: mask & 64 != 0,
                    reference_count: usize::from(mask),
                    file_depth: usize::from(mask % 8),
                    file_size_bytes,
                    ..Default::default()
                };
                let mut total = 0.0f64;
                signal.visit_prior(|_, _, value| total += value);
                assert_eq!(signal.prior_score().to_bits(), total.to_bits());
            }
        }
    }

    #[test]
    fn detects_generated_vendor_and_test_markers() {
        let signals = StaticQualitySignals::analyze(
            Path::new("vendor/generated/client_test.rs"),
            "// generated by tool\nfn test_case() {}",
            120,
        );

        assert!(signals.generated);
        assert!(signals.vendor);
        assert!(signals.test);
        assert!(signals.prior_score() < 0.0);
    }

    #[test]
    fn boosts_entry_points_manifests_and_reference_like_lines() {
        let signals = StaticQualitySignals::analyze(
            Path::new("src/lib.rs"),
            "pub mod search;\nuse crate::search::Index;\npub struct Engine;",
            90,
        );

        assert!(signals.entry_point);
        assert!(signals.public_entry_point);
        assert_eq!(signals.reference_count, 2);
        assert!(signals.prior_score() > 0.0);
    }
}
