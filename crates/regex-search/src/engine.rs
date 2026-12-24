use std::{
    fs, io,
    ops::Range,
    path::{Path, PathBuf},
};

use rayon::prelude::*;
use regex::Regex;
use repo_reaper_fs_walk::filesystem_files;

use super::{RegexSearchError, RegexSearchMatch, matches_from_ranges};

#[derive(Debug, Clone)]
pub struct RegexSearchEngine {
    root: PathBuf,
    respect_gitignore: bool,
}

impl RegexSearchEngine {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            respect_gitignore: true,
        }
    }

    pub fn with_respect_gitignore(mut self, respect_gitignore: bool) -> Self {
        self.respect_gitignore = respect_gitignore;
        self
    }

    pub fn search(&self, pattern: &str) -> Result<Vec<RegexSearchMatch>, RegexSearchError> {
        let mut matches = Vec::new();
        self.visit(pattern, |row| {
            matches.push(row);
            Ok(())
        })?;
        Ok(matches)
    }

    /// Inspect files concurrently, then emit results in path and byte order.
    /// Only the current batch of hits is kept live. Output errors stop the scan.
    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.regex.scan", level = "info", skip_all, fields(bytes = pattern.len())))]
    pub fn visit(
        &self,
        pattern: &str,
        mut emit: impl FnMut(RegexSearchMatch) -> io::Result<()>,
    ) -> Result<usize, RegexSearchError> {
        let regex = Regex::new(pattern).map_err(RegexSearchError::InvalidPattern)?;
        let paths = self.candidate_files();
        #[cfg(feature = "tracing")]
        tracing::info!(files = paths.len(), "scanning files");
        let mut count = 0;
        // Stream a single large file without materializing all of its ranges.
        if paths.len() < 8 || rayon::current_num_threads() == 1 {
            for path in &paths {
                if let Ok(content) = fs::read_to_string(path) {
                    let ranges = regex.find_iter(&content).map(|m| m.range());
                    for hit in matches_from_ranges(path, &content, ranges) {
                        emit(hit)?;
                        count += 1;
                    }
                }
            }
            return Ok(count);
        }
        let batch_size = (rayon::current_num_threads() * 16).min(96);
        for batch in paths.chunks(batch_size) {
            let results = batch
                .par_iter()
                .with_min_len(4)
                .map_init(|| regex.clone(), |worker, path| scan_file(path, worker))
                .collect::<Vec<_>>();
            for (path, result) in batch.iter().zip(results) {
                if let Some((content, ranges)) = result {
                    for hit in matches_from_ranges(path, &content, ranges.into_iter()) {
                        emit(hit)?;
                        count += 1;
                    }
                }
            }
        }
        Ok(count)
    }

    fn candidate_files(&self) -> Vec<PathBuf> {
        let mut files = filesystem_files(&self.root, self.respect_gitignore)
            .into_iter()
            .filter_map(Result::ok)
            .collect::<Vec<_>>();
        files.sort_unstable();
        files
    }
}

fn scan_file(path: &Path, regex: &Regex) -> Option<(String, Vec<Range<usize>>)> {
    let content = fs::read_to_string(path).ok()?;
    let ranges = regex
        .find_iter(&content)
        .map(|m| m.range())
        .collect::<Vec<_>>();
    (!ranges.is_empty()).then_some((content, ranges))
}
