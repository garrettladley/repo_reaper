//! Reuse compact per-file filters across requests on a fixed checkout.

mod short;

use std::{
    io,
    path::{Path, PathBuf},
    sync::OnceLock,
};

use regex::Regex;
use repo_reaper_fs_walk::{PathOrder, with_files};
use repo_reaper_regex_plan::plan_with_literal;
use repo_reaper_search_kernel::{may_have_key, record_windows, six_key, triple_key};
use short::ShortWords;

use crate::{
    RegexCandidatePlan as Plan, RegexMatchRef, RegexSearchError, Trigram,
    engine::{Source, visit_paths},
};

/// An ordered regular expression session. The caller must restart the
/// session after editing, adding or deleting files.
///
/// Create one with [`RegexSearchEngine::into_batch`](crate::RegexSearchEngine::into_batch).
///
/// ```
/// use repo_reaper_regex_search::RegexSearchEngine;
///
/// # let dir = tempfile::tempdir()?;
/// std::fs::write(dir.path().join("a.txt"), "alpha")?;
/// std::fs::write(dir.path().join("b.txt"), "beta")?;
/// let mut batch = RegexSearchEngine::new(dir.path()).into_batch();
/// batch.visit_borrowed("alpha", |_| Ok(()))?; // reads both files
///
/// let mut paths = Vec::new();
/// batch.visit_borrowed("beta", |hit| {
///     paths.push(hit.path.to_owned());
///     Ok(())
/// })?;
/// assert_eq!(paths, [dir.path().join("b.txt")]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct RegexBatch {
    root: PathBuf,
    respect_gitignore: bool,
    files: Option<Vec<FileEntry>>,
}

struct FileEntry {
    path: PathBuf,
    filter: OnceLock<Signature>,
}

impl AsRef<Path> for FileEntry {
    fn as_ref(&self) -> &Path {
        &self.path
    }
}

impl Source for &FileEntry {
    fn observe(&self, content: &str) {
        self.filter.get_or_init(|| Signature::new(content));
    }
}

impl RegexBatch {
    pub(crate) fn new(root: PathBuf, respect_gitignore: bool) -> Self {
        Self {
            root,
            respect_gitignore,
            files: None,
        }
    }

    /// Emits every match in path order, then by position, and returns the count.
    ///
    /// The first scan builds the filters in the same pass as matching.
    /// A failed first visit leaves the session uninitialized.
    ///
    /// Later scans use the file list from the first one and skip files whose
    /// filter rules the pattern out.
    ///
    /// ```
    /// use repo_reaper_regex_search::RegexSearchEngine;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "id=7 id=42")?;
    /// let mut batch = RegexSearchEngine::new(dir.path()).into_batch();
    /// assert!(batch.visit_borrowed("(", |_| Ok(())).is_err());
    ///
    /// let mut texts = Vec::new();
    /// let count = batch.visit_borrowed(r"id=\d+", |hit| {
    ///     texts.push(hit.matched_text.to_owned());
    ///     Ok(())
    /// })?;
    /// assert_eq!(count, 2);
    /// assert_eq!(texts, ["id=7", "id=42"]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.regex.batch", skip_all, fields(bytes = pattern.len(), first = self.files.is_none())))]
    pub fn visit_borrowed(
        &mut self,
        pattern: &str,
        mut emit: impl FnMut(RegexMatchRef<'_>) -> io::Result<()>,
    ) -> Result<usize, RegexSearchError> {
        let regex = Regex::new(pattern).map_err(RegexSearchError::InvalidPattern)?;
        if let Some(files) = &self.files {
            let plan = Filter::compile(pattern);
            let retained = files
                .iter()
                .filter(|doc| doc.filter.get().is_none_or(|s| plan.matches(s)))
                .map(|doc| doc.path.as_path());
            return visit_paths(retained, &regex, &mut emit).map_err(Into::into);
        }

        let mut files = Vec::new();
        let count = with_files(
            &self.root,
            self.respect_gitignore,
            None,
            PathOrder::Sorted,
            |entries| {
                let mut total = 0;
                let mut paths = entries.filter_map(Result::ok);
                loop {
                    let first = files.len();
                    let size = if first == 0 { 96 } else { 384 };
                    files.extend(paths.by_ref().take(size).map(|path| FileEntry {
                        path,
                        filter: OnceLock::new(),
                    }));
                    if first == files.len() {
                        return Ok::<_, io::Error>(total);
                    }
                    total += visit_paths(files[first..].iter(), &regex, &mut emit)?;
                }
            },
        )?;
        #[cfg(feature = "tracing")]
        tracing::info!(
            files = files.len(),
            signature_bytes = files
                .iter()
                .filter_map(|f| f.filter.get())
                .map(|s| s.0.len() * 2 + size_of::<ShortWords>())
                .sum::<usize>(),
            "prepared batch"
        );
        self.files = Some(files);
        Ok(count)
    }
}

struct Signature(Box<[u16]>, ShortWords);

impl Signature {
    fn new(text: &str) -> Self {
        let words = (text.len() / 4).clamp(8, 4096).next_power_of_two();
        let mut bits = vec![0; words];
        record_windows(&mut bits, text.as_bytes());
        Self(bits.into_boxed_slice(), ShortWords::new(text.as_bytes()))
    }
}

/// A Unicode trigram occupies at least three UTF-8 bytes. Any one triple
/// from that encoding is a necessary condition on the original file.
fn key(Trigram(chars): Trigram) -> u16 {
    let mut bytes = [0u8; 12];
    let mut offset = 0;
    for ch in chars {
        offset += ch.encode_utf8(&mut bytes[offset..]).len();
    }
    triple_key(bytes[0], bytes[1], bytes[2])
}

fn wide(&[a, b, c, d, e, f]: &[u8; 6]) -> u16 {
    six_key(triple_key(a, b, c), triple_key(d, e, f))
}

enum Filter {
    All,
    Word([u8; 2]),
    Keys(Vec<u16>),
    Any(Vec<Self>),
    Every(Vec<Self>),
}

impl From<Plan> for Filter {
    fn from(plan: Plan) -> Self {
        match plan {
            Plan::All => Self::All,
            Plan::And(grams) => Self::Keys(grams.into_iter().map(key).collect()),
            Plan::Or(items) => Self::Any(items.into_iter().map(Self::from).collect()),
            Plan::AllOf(items) => Self::Every(items.into_iter().map(Self::from).collect()),
        }
    }
}

impl Filter {
    fn compile(pattern: &str) -> Self {
        let (plan, run) = plan_with_literal(pattern);
        if run.len() == 2
            && let Some(word) = repo_reaper_regex_plan::short_word(pattern)
        {
            return Self::Word(word);
        }
        if run.len() < 6 {
            return Self::from(plan);
        }
        let keys = run
            .as_bytes()
            .array_windows::<6>()
            .rev()
            .map(wide)
            .collect();
        Self::Every(vec![Self::Keys(keys), Self::from(plan)])
    }

    fn matches(&self, sig: &Signature) -> bool {
        match self {
            Self::All => true,
            Self::Word(word) => sig.1.contains(*word),
            Self::Keys(keys) => keys.iter().all(|k| may_have_key(&sig.0, *k)),
            Self::Any(items) => items.iter().any(|p| p.matches(sig)),
            Self::Every(items) => items.iter().all(|p| p.matches(sig)),
        }
    }
}

/// Check the batch prefilter for a single source. Useful for diagnostics.
/// A positive answer always needs exact verification.
///
/// `false` means the pattern cannot match `content`. An invalid pattern is
/// always admitted, because reporting it is the matcher's job.
///
/// ```
/// use repo_reaper_regex_search::signature_admits;
///
/// assert!(signature_admits("needle", "a needle in a haystack"));
/// assert!(!signature_admits("needle", ""));
/// // Too short to filter on, so the matcher has to decide.
/// assert!(signature_admits("x", "abc"));
/// ```
pub fn signature_admits(pattern: &str, content: &str) -> bool {
    Filter::compile(pattern).matches(&Signature::new(content))
}

#[cfg(test)]
mod tests {
    use repo_reaper_one_indexed::OneIndexed;

    use super::*;
    use crate::RegexSearchEngine;

    #[test]
    fn failed_initialization_is_never_reused() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a"), "hit").unwrap();
        std::fs::write(dir.path().join("b"), "hit").unwrap();
        let mut batch = RegexSearchEngine::new(dir.path()).into_batch();
        assert!(batch.visit_borrowed("[", |_| Ok(())).is_err());
        assert!(batch.files.is_none());
        assert!(
            batch
                .visit_borrowed("hit", |_| Err(io::ErrorKind::BrokenPipe.into()))
                .is_err()
        );
        assert!(batch.files.is_none());
        assert_eq!(batch.visit_borrowed("miss", |_| Ok(())).unwrap(), 0);
        assert_eq!(batch.visit_borrowed("hit", |_| Ok(())).unwrap(), 2);
    }

    #[test]
    fn a_streamed_miss_is_still_a_candidate_for_later_patterns() {
        let dir = tempfile::tempdir().unwrap();
        for i in 0..8 {
            std::fs::write(dir.path().join(i.to_string()), "filler").unwrap();
        }
        let path = dir.path().join("large");
        let mut bytes = vec![b'x'; 6 << 20];
        for row in bytes.chunks_mut(1 << 14) {
            *row.last_mut().unwrap() = b'\n';
        }
        let end = bytes.len();
        bytes.extend_from_slice("βneedle".as_bytes());
        std::fs::write(&path, &bytes).unwrap();
        bytes.push(0xff);
        std::fs::write(dir.path().join("invalid"), bytes).unwrap();

        let mut batch = RegexSearchEngine::new(dir.path()).into_batch();
        assert_eq!(batch.visit_borrowed("absent", |_| panic!()).unwrap(), 0);
        for pattern in ["βneedle", "βne+dle", r"βneedle\z"] {
            let count = batch
                .visit_borrowed(pattern, |m| {
                    assert_eq!(m.path, path);
                    assert_eq!(m.byte_range, end..end + 8);
                    let line = OneIndexed::new(385).unwrap();
                    assert_eq!(m.line_range, line..=line);
                    assert_eq!(m.matched_text, "βneedle");
                    Ok(())
                })
                .unwrap();
            assert_eq!(count, 1);
        }
    }

    #[test]
    fn word_boundaries_require_unbroken_ascii_pairs() {
        for pattern in [r"\bid\b", r"(?-u:\bid\b)", r"\bi\x64\b", r"(?-u:\b)id\b"] {
            assert!(
                matches!(Filter::compile(pattern), Filter::Word(_)),
                "{pattern}"
            );
            for text in [
                "id",
                ".id ",
                "abcdef id",
                "_é id",
                "id😀",
                "id\0",
                "012345.id",
            ] {
                assert!(signature_admits(pattern, text));
            }
            assert!(!signature_admits(pattern, "identity invalid_id"));
        }
        for pattern in [
            r"\bid",
            r"id\b",
            r"\Bid\B",
            r"(?i)\bid\b",
            r"\bid\b|ok",
            r"\bi\.\b",
            r"\bβ\b",
        ] {
            assert!(
                !matches!(Filter::compile(pattern), Filter::Word(_)),
                "{pattern}"
            );
        }
    }

    #[test]
    fn plans_cover_unicode_and_unconstrained_branches() {
        for (pattern, text) in [
            ("abc|.", "🍩"),
            ("a😀β", "a😀β\n"),
            ("(?i)Σςẞ", "σσß"),
            ("(?:a|b)cd+", "bcddd"),
            ("αβ(🍎|茶)+", "αβ茶"),
            ("^", ""),
            ("a\\x00b", "a\0b"),
        ] {
            assert!(Regex::new(pattern).unwrap().is_match(text));
            assert!(signature_admits(pattern, text));
        }
        assert!(!signature_admits("needle", ""));
    }

    quickcheck::quickcheck! {
        fn literal_occurs_after_utf8_padding(left:String,needle:String,right:String)->bool {
            signature_admits(&regex::escape(&needle),&format!("{left}{needle}{right}"))
        }
    }
}
