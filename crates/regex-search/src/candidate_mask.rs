//! Compact postings with one bit per residue class of positions and successors.

use std::collections::{BTreeSet, HashMap};

use repo_reaper_search_kernel::{align_starts, lower_bound, record_bit, remove, upsert};
use repo_reaper_types::DocId;

use super::Trigram;

#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Mask {
    positions: u16,
    successors: u16,
}

pub(crate) type Postings = HashMap<Trigram, Vec<(u32, Mask)>>;

#[inline]
fn bucket(c: char) -> u16 {
    c as u16 & 15
}

/// Iterate Unicode scalar trigrams without allocating a character vector.
pub(crate) fn visit(text: &str, mut emit: impl FnMut(Trigram, usize, Option<char>)) -> usize {
    let mut chars = text.chars().peekable();
    let (Some(mut a), Some(mut b)) = (chars.next(), chars.next()) else {
        return 0;
    };
    let mut count = 0;
    while let Some(c) = chars.next() {
        emit(Trigram([a, b, c]), count, chars.peek().copied());
        count += 1;
        a = b;
        b = c;
    }
    count
}

pub(crate) fn add(postings: &mut Postings, id: DocId, content: &str) {
    let key = id.as_u32();
    visit(content, |trigram, offset, next| {
        let rows = postings.entry(trigram).or_default();
        let mask = match rows.last_mut() {
            Some((last, mask)) if *last == key => mask,
            Some((last, _)) if *last > key => {
                let pos = lower_bound(rows, key);
                if rows[pos].0 != key {
                    upsert(rows, key, Mask::default());
                }
                &mut rows[pos].1
            }
            _ => {
                rows.push((key, Mask::default()));
                &mut rows.last_mut().unwrap().1
            }
        };
        mask.positions = record_bit(mask.positions, offset as u16 & 15);
        if let Some(c) = next {
            mask.successors = record_bit(mask.successors, bucket(c));
        }
    });
}

pub(crate) fn discard(postings: &mut Postings, id: DocId) {
    postings.retain(|_, rows| {
        remove(rows, id.as_u32());
        !rows.is_empty()
    });
}

pub(crate) fn filter(
    postings: &Postings,
    literal: &str,
    mut candidates: BTreeSet<DocId>,
) -> BTreeSet<DocId> {
    if candidates.is_empty() {
        return candidates;
    }
    let mut requirements = Vec::new();
    let mut missing = false;
    let len = visit(literal, |gram, pos, next| {
        if let Some(rows) = postings.get(&gram) {
            let successor = next.map_or(0, |c| record_bit(0, bucket(c)));
            requirements.push((rows, pos as u16 & 15, successor));
        } else {
            missing = true;
        }
    });
    if len < 2 {
        return candidates;
    }
    if missing {
        return BTreeSet::new();
    }
    requirements.sort_unstable_by_key(|(rows, _, _)| rows.len());
    candidates.retain(|id| {
        let key = id.as_u32();
        let mut starts = u16::MAX;
        for &(rows, offset, successor) in &requirements {
            let Some(&(doc, mask)) = rows.get(lower_bound(rows, key)) else {
                return false;
            };
            if doc != key || mask.successors & successor != successor {
                return false;
            }
            starts = align_starts(starts, mask.positions, offset);
            if starts == 0 {
                return false;
            }
        }
        true
    });
    candidates
}
