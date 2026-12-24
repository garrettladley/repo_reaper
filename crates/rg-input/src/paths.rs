//! Explicit whole-file candidates from `rg -l -0` and similar tools.

use std::{
    collections::BTreeSet,
    io::{BufRead, Read},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use repo_reaper_search_kernel::path_size;

use crate::Scope;

const MAX_PATH: usize = 64 * 1024;

/// Resolve relative paths against the process directory, as for JSON input.
/// Check containment after following symlinks. Distinct spellings of one
/// canonical file share a single document and a single read.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(name = "rr.rg.paths", skip_all)
)]
pub fn read_paths(input: impl BufRead, scope: &Scope) -> Result<BTreeSet<PathBuf>> {
    let raw = records(input)?;
    let verified: Vec<_> = raw
        .into_par_iter()
        .map(|name| {
            let path = Path::new(&name)
                .canonicalize()
                .context("invalid input path")?;
            let relative = scope.relative(&path)?;
            ensure!(relative.to_str().is_some(), "expected a UTF-8 source path");
            Ok(relative)
        })
        .collect();
    verified.into_iter().collect()
}

fn records(mut input: impl BufRead) -> Result<BTreeSet<String>> {
    let mut paths = BTreeSet::new();
    let mut record = Vec::new();
    loop {
        record.clear();
        let len = input
            .by_ref()
            .take(MAX_PATH as u64 + 2)
            .read_until(0, &mut record)?;
        if len == 0 {
            return Ok(paths);
        }
        let n = path_size(&record, MAX_PATH)
            .context("expected nonempty NUL-terminated paths of at most 64 KiB")?;
        let path = std::str::from_utf8(&record[..n]).context("expected a UTF-8 input path")?;
        if !paths.contains(path) {
            paths.insert(path.to_owned());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::BufReader;

    use super::*;

    #[test]
    fn record_validation_is_bounded_and_does_not_trim_names() {
        let mut full = vec![b'x'; MAX_PATH];
        full.push(0);
        assert!(records(full.as_slice()).is_ok());
        full.insert(0, b'y');
        for invalid in [full.as_slice(), b"a\0\0", b"a", b"\0", b"\xff\0"] {
            assert!(records(invalid).is_err());
        }
        let text = b"b\0\nfile\t \0b\0";
        assert_eq!(
            records(BufReader::with_capacity(1, text.as_slice())).unwrap(),
            BTreeSet::from(["b".to_owned(), "\nfile\t ".to_owned()])
        );
        assert!(records(b"".as_slice()).unwrap().is_empty());
    }

    quickcheck::quickcheck! {
        fn input_order_and_chunk_boundaries_do_not_change_the_set(names:Vec<String>, capacity:u8)->bool {
            let mut data=Vec::new();
            let mut unique=BTreeSet::new();
            for name in names {
                if !name.is_empty() && name.len()<=MAX_PATH && !name.contains('\0') {
                    data.extend_from_slice(name.as_bytes());
                    data.push(0);
                    unique.insert(name);
                }
            }
            let input=BufReader::with_capacity(usize::from(capacity)+1,data.as_slice());
            records(input).is_ok_and(|paths|paths==unique)
        }
    }
}
