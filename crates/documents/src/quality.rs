use std::{
    collections::HashMap,
    path::{Component, Path},
};

#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub struct StaticQualitySignals {
    #[serde(default)]
    pub role: DocumentRole,
    pub file_depth: usize,
    pub file_size_bytes: u64,
    pub generated: bool,
    pub vendor: bool,
    pub test: bool,
    pub entry_point: bool,
    pub readme: bool,
    pub config_or_manifest: bool,
    pub public_entry_point: bool,
    pub reference_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum DocumentRole {
    #[default]
    Source,
    Documentation,
    History,
    Example,
    Resource,
}

impl StaticQualitySignals {
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "rr.document.quality",
            level = "trace",
            skip_all,
            fields(file_size_bytes = file_size_bytes)
        )
    )]
    pub fn analyze(path: &Path, content: &str, file_size_bytes: u64) -> Self {
        let mut normalized_path = path.to_string_lossy().into_owned();
        normalized_path.make_ascii_lowercase();
        if normalized_path.contains('\\') {
            normalized_path = normalized_path.replace('\\', "/");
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
        let generated = is_generated(&normalized_path, content);
        let vendor = is_vendor_path(&normalized_path);
        let (test, role) = classify(&normalized_path, file_name, original_name);
        let entry_point = is_entry_point(file_name);
        let readme = file_name == "readme.md" || file_name == "readme";
        let config_or_manifest = is_config_or_manifest(file_name);
        let public_entry_point = is_public_entry_point(content);
        let reference_count = approximate_reference_count(content);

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

    #[inline]
    pub fn prior_score(&self) -> f64 {
        let mut score = 0.0;
        self.visit_prior(|_, _, value| score += value);
        score
    }

    /// The same contributions drive ranking and score explanations, in order.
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

fn is_generated(normalized_path: &str, content: &str) -> bool {
    normalized_path.starts_with("generated/")
        || normalized_path.starts_with("gen/")
        || normalized_path.contains(".min.")
        || (content.len() > 16384 && !content.as_bytes()[..8192].contains(&b'\n'))
        || normalized_path.contains("/generated/")
        || normalized_path.contains("/gen/")
        || normalized_path.ends_with(".generated.rs")
        || normalized_path.ends_with(".pb.go")
        || normalized_path.ends_with(".pb.rs")
        || content
            .lines()
            .take(8)
            .any(|line| line.to_ascii_lowercase().contains("generated"))
}

fn is_vendor_path(normalized_path: &str) -> bool {
    normalized_path.contains("/vendor/")
        || normalized_path.starts_with("vendor/")
        || normalized_path.contains("/node_modules/")
        || normalized_path.starts_with("node_modules/")
        || normalized_path.contains("/third_party/")
        || normalized_path.starts_with("third_party/")
        || normalized_path.contains("/target/")
        || normalized_path.starts_with("target/")
        || normalized_path.contains("/dist/")
        || normalized_path.starts_with("dist/")
        || normalized_path.contains("/build/")
        || normalized_path.starts_with("build/")
}

fn classify(path: &str, name: &str, original: &str) -> (bool, DocumentRole) {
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
    for component in path.split('/') {
        match component {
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
    (test, role)
}

fn is_entry_point(file_name: &str) -> bool {
    matches!(
        file_name.rsplit_once('.'),
        Some(("main" | "lib" | "mod" | "index", _))
    )
}

fn is_config_or_manifest(file_name: &str) -> bool {
    matches!(
        file_name,
        "cargo.toml"
            | "pyproject.toml"
            | "package.json"
            | "tsconfig.json"
            | "dockerfile"
            | "makefile"
            | "justfile"
            | "readme.md"
    ) || file_name.ends_with(".yaml")
        || file_name.ends_with(".yml")
        || file_name.ends_with(".toml")
        || file_name.ends_with(".json")
}

fn is_public_entry_point(content: &str) -> bool {
    content.lines().take(80).any(|line| {
        let trimmed = line.trim_start();
        trimmed.starts_with("pub fn main")
            || trimmed.starts_with("fn main")
            || trimmed.starts_with("pub mod ")
            || trimmed.starts_with("pub struct ")
            || trimmed.starts_with("pub enum ")
            || trimmed.starts_with("export ")
            || trimmed.starts_with("def main")
    })
}

fn approximate_reference_count(content: &str) -> usize {
    content
        .lines()
        .filter(|line| {
            let trimmed = line.trim_start();
            trimmed.starts_with("use ")
                || trimmed.starts_with("pub use ")
                || trimmed.starts_with("pub mod ")
                || trimmed.starts_with("mod ")
                || trimmed.starts_with("import ")
                || trimmed.starts_with("from ")
                || trimmed.starts_with("#include ")
                || trimmed.starts_with("require(")
        })
        .count()
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::StaticQualitySignals;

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
