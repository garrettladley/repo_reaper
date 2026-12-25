use std::{
    fs::File,
    io::{self, BufReader},
    path::Path,
};

use anyhow::Result;
use repo_reaper_index::InvertedIndex;
use repo_reaper_passages::{Passage, PassageQuery};
use repo_reaper_rg_input::{Block, Matches, Scope};
use repo_reaper_tokenizer::{Config, FieldAnalyzer};

use crate::Args;

pub(crate) fn read(args: &Args, scope: &Scope) -> Result<Option<Matches>> {
    if args.stdin || args.rg_json.as_deref() == Some(Path::new("-")) {
        return Ok(Some(repo_reaper_rg_input::read(io::stdin().lock(), scope)?));
    }
    args.rg_json
        .as_ref()
        .map(|path| repo_reaper_rg_input::read(BufReader::new(File::open(path)?), scope))
        .transpose()
}

/// Aggregate the supplied regions for file ranking. Preserve their separate
/// source coordinates for localization. Never persist a partial document.
pub(crate) fn augment(
    matches: &Matches,
    index: &mut InvertedIndex,
    args: &Args,
    config: &Config,
    scope: &Scope,
    selected: Option<&std::collections::HashSet<&str>>,
) -> Result<()> {
    if let Some(input) = &args.rg_json
        && input != Path::new("-")
        && let Ok(relative) = scope.relative(&input.canonicalize()?)
    {
        index.remove_document(&relative);
    }
    index.add_regions(
        matches,
        config,
        args.ranking_algorithm.index_mode(),
        selected,
    );
    Ok(())
}

pub(crate) fn best<'a>(
    query: &PassageQuery<'_>,
    path: &Path,
    blocks: &'a [Block],
    analyzer: FieldAnalyzer,
    lines: usize,
) -> Option<Passage<'a>> {
    blocks
        .iter()
        .filter_map(|block| {
            let mut p = query.select_in(path, block.first_line, &block.content, analyzer, lines)?;
            let preceding = block.first_line.to_zero_indexed();
            p.start = p.start.checked_add(preceding)?;
            p.end = p.end.checked_add(preceding)?;
            p.start_byte = p.start_byte.checked_add(block.start_byte)?;
            p.end_byte = p.end_byte.checked_add(block.start_byte)?;
            Some(p)
        })
        .max_by_key(|p| (p.coverage, std::cmp::Reverse(p.start)))
}
