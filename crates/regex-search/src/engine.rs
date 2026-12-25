use std::{
    fs::File,
    io::{self, Read},
    ops::Range,
    path::{Path, PathBuf},
};

use rayon::prelude::*;
use regex::Regex;
use repo_reaper_fs_walk::{PathOrder, with_files};
use repo_reaper_search_kernel::batch_width;

use super::{RegexMatchRef, RegexSearchError, RegexSearchMatch, matches_from_ranges};

/// Searches a directory by scanning every file, with no index.
///
/// Results come in path order, then by position in the file. Files that are not
/// UTF-8 or cannot be read are skipped, and a root that does not exist simply
/// has no matches. Hidden files are searched and `.git` is not.
///
/// ```
/// use repo_reaper_regex_search::RegexSearchEngine;
///
/// # let dir = tempfile::tempdir()?;
/// std::fs::write(dir.path().join("b.rs"), "todo two")?;
/// std::fs::write(dir.path().join("a.rs"), "todo one")?;
/// let matches = RegexSearchEngine::new(dir.path()).search(r"todo \w+")?;
/// let texts: Vec<_> = matches.iter().map(|m| m.matched_text.as_str()).collect();
/// assert_eq!(texts, ["todo one", "todo two"]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct RegexSearchEngine {
    root: PathBuf,
    respect_gitignore: bool,
}

impl RegexSearchEngine {
    /// Searches the files under `root`, honoring gitignore rules. Reads nothing yet.
    ///
    /// Each search walks the directory again, so it sees the current files.
    ///
    /// ```
    /// use repo_reaper_regex_search::RegexSearchEngine;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// let engine = RegexSearchEngine::new(dir.path());
    /// assert!(engine.search("needle")?.is_empty());
    ///
    /// std::fs::write(dir.path().join("a.txt"), "needle")?;
    /// assert_eq!(engine.search("needle")?.len(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            respect_gitignore: true,
        }
    }

    /// Sets whether gitignore rules exclude files. They do by default, but only
    /// inside a Git repository.
    ///
    /// ```
    /// use repo_reaper_regex_search::RegexSearchEngine;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::create_dir(dir.path().join(".git"))?;
    /// std::fs::write(dir.path().join(".gitignore"), "*.log\n")?;
    /// std::fs::write(dir.path().join("a.log"), "needle")?;
    ///
    /// let engine = RegexSearchEngine::new(dir.path());
    /// assert!(engine.search("needle")?.is_empty());
    /// assert_eq!(engine.with_respect_gitignore(false).search("needle")?.len(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_respect_gitignore(mut self, respect_gitignore: bool) -> Self {
        self.respect_gitignore = respect_gitignore;
        self
    }

    /// Start a stream of requests over this fixed checkout. Nothing is read
    /// until the first valid pattern arrives.
    ///
    /// ```
    /// use repo_reaper_regex_search::RegexSearchEngine;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "alpha beta")?;
    /// let mut batch = RegexSearchEngine::new(dir.path()).into_batch();
    /// assert_eq!(batch.visit_borrowed("alpha", |_| Ok(()))?, 1);
    /// assert_eq!(batch.visit_borrowed("gamma", |_| Ok(()))?, 0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn into_batch(self) -> crate::RegexBatch {
        crate::RegexBatch::new(self.root, self.respect_gitignore)
    }

    /// Collects every match in path order, then by position in the file.
    ///
    /// Fails only if the pattern is invalid.
    ///
    /// ```
    /// use repo_reaper_regex_search::RegexSearchEngine;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "alpha\nbeta\n")?;
    /// let matches = RegexSearchEngine::new(dir.path()).search(r"(?m)^beta$")?;
    /// assert_eq!(matches.len(), 1);
    /// assert_eq!(matches[0].byte_range, 6..10);
    /// assert_eq!(matches[0].line_range.start().get(), 2);
    /// assert_eq!(matches[0].line_range.end().get(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn search(&self, pattern: &str) -> Result<Vec<RegexSearchMatch>, RegexSearchError> {
        let mut matches = Vec::new();
        self.visit(pattern, |row| {
            matches.push(row);
            Ok(())
        })?;
        Ok(matches)
    }

    /// Inspect files concurrently, then emit results in path and byte order.
    /// Use [Self::visit_borrowed] when the output does not outlive the visit.
    ///
    /// Returns the number of matches emitted. An error from `emit` stops the scan
    /// and comes back as [`RegexSearchError::Output`].
    ///
    /// ```
    /// use repo_reaper_regex_search::RegexSearchEngine;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "id=7 id=42")?;
    /// let mut kept = Vec::new();
    /// let count = RegexSearchEngine::new(dir.path()).visit(r"id=\d+", |hit| {
    ///     kept.push(hit.matched_text);
    ///     Ok(())
    /// })?;
    /// assert_eq!(count, 2);
    /// assert_eq!(kept, ["id=7", "id=42"]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn visit(
        &self,
        pattern: &str,
        mut emit: impl FnMut(RegexSearchMatch) -> io::Result<()>,
    ) -> Result<usize, RegexSearchError> {
        self.visit_borrowed(pattern, |hit| emit(hit.into_owned()))
    }

    /// Emit borrowed hits in order. Large files and dense matches are
    /// streamed by the output thread. Output errors stop the scan.
    ///
    /// Returns the number of matches emitted.
    ///
    /// ```
    /// use std::io::Write;
    /// use repo_reaper_regex_search::RegexSearchEngine;
    ///
    /// # let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "id=7\nid=42\n")?;
    /// let mut out = Vec::new();
    /// let count = RegexSearchEngine::new(dir.path()).visit_borrowed(r"id=\d+", |hit| {
    ///     writeln!(out, "{}:{}", hit.line_range.start(), hit.matched_text)
    /// })?;
    /// assert_eq!(count, 2);
    /// assert_eq!(out, b"1:id=7\n2:id=42\n");
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.regex.scan", level = "info", skip_all, fields(bytes = pattern.len())))]
    pub fn visit_borrowed(
        &self,
        pattern: &str,
        mut emit: impl FnMut(RegexMatchRef<'_>) -> io::Result<()>,
    ) -> Result<usize, RegexSearchError> {
        let regex = Regex::new(pattern).map_err(RegexSearchError::InvalidPattern)?;
        with_files(
            &self.root,
            self.respect_gitignore,
            None,
            PathOrder::Sorted,
            |entries| {
                visit_paths(entries.filter_map(Result::ok), &regex, &mut emit).map_err(Into::into)
            },
        )
    }
}

/// Ordinary scans have no side effects. During batch setup, a source can
/// also record a conservative filter while its text is in the worker.
pub(crate) trait Source: AsRef<Path> + Sync {
    fn observe(&self, _content: &str) {}
}
impl Source for PathBuf {}
impl Source for &Path {}

pub(crate) fn visit_paths<P: Source>(
    mut paths: impl Iterator<Item = P>,
    regex: &Regex,
    emit: &mut impl FnMut(RegexMatchRef<'_>) -> io::Result<()>,
) -> io::Result<usize> {
    let mut files = Vec::with_capacity(MAX_FILES);
    files.extend(paths.by_ref().take(8));
    let workers = if files.len() < 8 {
        1
    } else {
        rayon::current_num_threads()
    };
    let batch_size = (workers * 16).min(MAX_FILES);
    let mut buffers = Buffers::default();
    let mut count = 0;
    #[cfg(feature = "tracing")]
    let mut scanned = 0usize;
    loop {
        files.extend(paths.by_ref().take(batch_size - files.len()));
        if files.is_empty() {
            break;
        }
        #[cfg(feature = "tracing")]
        {
            scanned += files.len();
        }
        count += buffers.scan(&files, regex, workers, emit)?;
        files.clear();
    }
    #[cfg(feature = "tracing")]
    tracing::info!(files = scanned, matches = count, "scanned files");
    Ok(count)
}

#[derive(Default)]
struct Buffers {
    jobs: Vec<Option<Job>>,
    sizes: Vec<u64>,
}

impl Buffers {
    fn scan(
        &mut self,
        batch: &[impl Source],
        regex: &Regex,
        workers: usize,
        emit: &mut impl FnMut(RegexMatchRef<'_>) -> io::Result<()>,
    ) -> io::Result<usize> {
        if batch.len() < 8 || workers == 1 {
            return serial(batch, regex, emit);
        }
        batch
            .par_iter()
            .with_min_len(4)
            .map_init(|| regex.clone(), |worker, path| prepare(path, worker))
            .unzip_into_vecs(&mut self.jobs, &mut self.sizes);
        // Retry with one descriptor at a time under descriptor pressure.
        if self.jobs.iter().any(Option::is_none) {
            self.jobs.clear();
            return serial(batch, regex, emit);
        }
        let mut count = 0;
        let mut from = 0;
        while from < batch.len() {
            let width = batch_width(&self.sizes[from..], MAX_BYTES);
            let until = from + width;
            let group = &mut self.jobs[from..until];
            let lengths = &self.sizes[from..until];
            if lengths.iter().any(|&len| len != 0) {
                group
                    .par_iter_mut()
                    .zip(lengths)
                    .zip(&batch[from..until])
                    .with_min_len((width / workers / 2).clamp(1, 4))
                    .for_each_init(
                        || regex.clone(),
                        |worker, ((job, &len), path)| {
                            if let Some(job) = job {
                                job.read(len, worker, path);
                            }
                        },
                    );
            }
            for (path, job) in batch[from..until].iter().zip(group) {
                if let Some(scan) = job.take().and_then(|job| job.scan) {
                    count += scan.emit(path, regex, emit)?;
                }
            }
            from = until;
        }

        Ok(count)
    }
}

fn serial(
    paths: &[impl Source],
    regex: &Regex,
    emit: &mut impl FnMut(RegexMatchRef<'_>) -> io::Result<()>,
) -> io::Result<usize> {
    let mut count = 0;
    for path in paths {
        if let Ok(file) = File::open(path) {
            count += finish(path, file, Vec::new(), regex, emit)?;
        }
    }
    Ok(count)
}

/// Large files and files that grew after the length check run on the
/// emitting thread. Never discard bytes already read from a growing file.
fn finish(
    path: &impl Source,
    mut file: File,
    mut bytes: Vec<u8>,
    regex: &Regex,
    emit: &mut impl FnMut(RegexMatchRef<'_>) -> io::Result<()>,
) -> io::Result<usize> {
    if bytes.is_empty()
        && let Ok(meta) = file.metadata()
    {
        if meta.len() > MAX_BYTES && meta.is_file() {
            if let Some(count) = super::streamed::visit(&mut file, path.as_ref(), regex, emit)? {
                return Ok(count);
            }
        } else if meta.len() <= MAX_BYTES {
            bytes.reserve_exact(meta.len() as usize + 1);
        }
    }
    if file.read_to_end(&mut bytes).is_ok()
        && let Ok(content) = String::from_utf8(bytes)
    {
        path.observe(&content);
        stream(path.as_ref(), &content, regex, emit)
    } else {
        Ok(0)
    }
}

fn stream(
    path: &Path,
    content: &str,
    regex: &Regex,
    emit: &mut impl FnMut(RegexMatchRef<'_>) -> io::Result<()>,
) -> io::Result<usize> {
    let ranges = regex.find_iter(content).map(|m| m.range());
    let mut count = 0;
    for hit in matches_from_ranges(path, content, ranges) {
        emit(hit)?;
        count += 1;
    }
    Ok(count)
}

const MAX_FILES: usize = 64;
const MAX_BYTES: u64 = 6 << 20;
pub(super) const MAX_RANGES: usize = 2048;

struct Job {
    file: Option<File>,
    scan: Option<Scan>,
}

impl Job {
    fn read(&mut self, len: u64, regex: &Regex, path: &impl Source) {
        if let Some(file) = self.file.take() {
            self.scan = scan_file(file, len, regex, |text| path.observe(text));
        }
    }
}

// Small inputs finish while opening, bounded by one budget across the
// batch. Defer larger inputs for a second, independently bounded group.
fn prepare(path: &impl Source, regex: &Regex) -> (Option<Job>, u64) {
    let Ok(file) = File::open(path) else {
        return (None, 0);
    };
    let len = file.metadata().map_or(0, |metadata| metadata.len());
    let mut job = Job {
        file: Some(file),
        scan: None,
    };
    if len <= MAX_BYTES / MAX_FILES as u64 {
        job.read(len, regex, path);
        (Some(job), 0)
    } else {
        (Some(job), len)
    }
}

enum Scan {
    Buffered(String, Vec<Range<usize>>),
    Dense(String),
    Deferred(File, Vec<u8>),
}

impl Scan {
    fn emit(
        self,
        path: &impl Source,
        regex: &Regex,
        emit: &mut impl FnMut(RegexMatchRef<'_>) -> io::Result<()>,
    ) -> io::Result<usize> {
        match self {
            Self::Buffered(content, ranges) => {
                let count = ranges.len();
                for hit in matches_from_ranges(path.as_ref(), &content, ranges.into_iter()) {
                    emit(hit)?;
                }
                Ok(count)
            }
            Self::Dense(content) => stream(path.as_ref(), &content, regex, emit),
            Self::Deferred(file, prefix) => finish(path, file, prefix, regex, emit),
        }
    }
}

fn scan_file(mut file: File, len: u64, regex: &Regex, observe: impl FnOnce(&str)) -> Option<Scan> {
    if len > MAX_BYTES {
        return Some(Scan::Deferred(file, Vec::new()));
    }
    // Bound reads even if a writer appends after the length check.
    let mut bytes = Vec::with_capacity(len as usize + 1);
    file.by_ref().take(len + 1).read_to_end(&mut bytes).ok()?;
    if bytes.len() > len as usize {
        return Some(Scan::Deferred(file, bytes));
    }
    let content = String::from_utf8(bytes).ok()?;
    observe(&content);
    let mut ranges = Vec::new();
    for found in regex.find_iter(&content) {
        if ranges.len() == MAX_RANGES {
            // Restart the original iterator over the same immutable text.
            // Resuming at a byte offset would change empty-match semantics.
            return Some(Scan::Dense(content));
        }
        ranges.push(found.range());
    }
    (!ranges.is_empty()).then_some(Scan::Buffered(content, ranges))
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn growth_across_utf8_boundaries_never_loses_a_prefix() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("growing");
        let content = "a\nβ🔬\nfind\n";
        fs::write(&path, content).unwrap();
        let regex = Regex::new("β🔬\\nfind").unwrap();
        for size in [0, 1, 2, 4, 6, content.len() as u64, MAX_BYTES + 1] {
            let scan = scan_file(File::open(&path).unwrap(), size, &regex, |_| {}).unwrap();
            let count = scan
                .emit(&path, &regex, &mut |row| {
                    assert_eq!(row.byte_range, 2..content.len() - 1);
                    assert_eq!(row.line_range.start().get(), 2);
                    assert_eq!(row.line_range.end().get(), 3);
                    assert_eq!(row.matched_text, "β🔬\nfind");
                    Ok(())
                })
                .unwrap();
            assert_eq!(count, 1);
        }
    }

    #[test]
    fn only_bounded_lists_are_retained() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("dense");
        let regex = Regex::new("x").unwrap();
        let scan = |n| {
            fs::write(&path, "x".repeat(n)).unwrap();
            scan_file(File::open(&path).unwrap(), n as u64, &regex, |_| {}).unwrap()
        };
        assert!(
            matches!(scan(MAX_RANGES), Scan::Buffered(_, ranges) if ranges.len() == MAX_RANGES)
        );
        assert!(matches!(scan(MAX_RANGES + 1), Scan::Dense(_)));
    }
}
