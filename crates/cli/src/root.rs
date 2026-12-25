use std::{
    fs::{self, File},
    path::Path,
};

use anyhow::{Context, Result, ensure};

/// Rejects a root that cannot be searched. A walk only skips what it cannot
/// read, so without this a bad root looks like one with no files.
pub(crate) fn check(root: &Path) -> Result<()> {
    let meta = fs::metadata(root).context("invalid search root")?;
    // Opening a pipe could block, so check the type first.
    ensure!(
        meta.is_file() || meta.is_dir(),
        "expected a file or directory"
    );
    if meta.is_dir() {
        fs::read_dir(root).map(drop)
    } else {
        File::open(root).map(drop)
    }
    .context("invalid search root")
}
