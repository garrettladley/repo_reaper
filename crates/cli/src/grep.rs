use std::{
    fs::File,
    io::{self, BufReader},
    path::Path,
};

use anyhow::Result;
use repo_reaper_index::{IndexCorpusDocument, IndexMode, InvertedIndex};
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
) -> Result<()> {
    if let Some(input) = &args.rg_json
        && input != Path::new("-")
        && let Ok(relative) = scope.relative(&input.canonicalize()?)
    {
        index.remove_document(&relative);
    }
    let changed = matches
        .iter()
        .filter(|(path, _)| index.doc_id(path).is_none())
        .map(|(path, blocks)| {
            let mut content = String::with_capacity(blocks.iter().map(|b| b.content.len()).sum());
            for block in blocks {
                content.push_str(&block.content);
            }
            IndexCorpusDocument {
                path: path.clone(),
                file_size_bytes: content.len() as u64,
                content,
            }
        })
        .collect();
    index.replace_batch(
        &[],
        changed,
        config,
        IndexMode::for_ranking(args.ranking_algorithm.needs_fielded_index()),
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
            p.start += block.first_line - 1;
            p.end += block.first_line - 1;
            p.start_byte += block.start_byte;
            p.end_byte += block.start_byte;
            Some(p)
        })
        .max_by_key(|p| (p.coverage, std::cmp::Reverse(p.start)))
}
