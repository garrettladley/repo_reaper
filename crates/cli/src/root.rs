use std::{
    fs::{self, File},
    path::Path,
};

use anyhow::{Context, Result, ensure};

/// Rejects a root that cannot be searched. A walk only skips what it cannot
/// read, so without this a bad root looks like one with no files.
pub(crate) fn check(root: &Path) -> Result<()> {
    let invalid = || format!("invalid search root '{}'", root.display());
    let meta = fs::metadata(root).with_context(invalid)?;
    // Opening a pipe could block, so check the type first.
    ensure!(
        meta.is_file() || meta.is_dir(),
        "invalid search root '{}': expected a file or directory",
        root.display()
    );
    if meta.is_dir() {
        fs::read_dir(root).map(drop)
    } else {
        File::open(root).map(drop)
    }
    .with_context(invalid)
}
