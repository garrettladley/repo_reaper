//! Assign document-local IDs in first-occurrence order, including when
//! the caller supplies an unordered vocabulary shared by every document.

use std::{collections::HashSet, hash::BuildHasher};

use hashbrown::HashTable;
use repo_reaper_postings::TermBuilder;
use repo_reaper_search_kernel::{DocumentSlots, MAX_QUERY_TERMS, QueryTerms, TermMask};

use super::TermBuffer;

pub(crate) struct Selection<'a> {
    words: &'a HashSet<&'a str>,
    mask: TermMask,
    small: Option<QueryTerms<'a>>,
}

impl<'a> Selection<'a> {
    pub fn new(words: &'a HashSet<&'a str>) -> Self {
        let small = (words.len() <= MAX_QUERY_TERMS).then(|| {
            let mut terms = QueryTerms::with_capacity(words.len());
            for word in words {
                assert!(terms.push(word, 0));
            }
            terms
        });
        Self {
            words,
            mask: words.iter().copied().collect(),
            small,
        }
    }
}

pub(super) trait Dictionary {
    fn id(&mut self, token: &str) -> Option<usize>;
    fn builder(&mut self, id: usize) -> &mut TermBuilder;
    fn entries(self) -> TermBuffer<TermBuilder>;
}

pub(super) struct Selected<'a> {
    lookup: &'a QueryTerms<'a>,
    ids: DocumentSlots,
    rows: TermBuffer<TermBuilder>,
}

impl<'a> Selected<'a> {
    pub fn new(selection: &'a Selection<'a>) -> Option<Self> {
        Some(Self {
            lookup: selection.small.as_ref()?,
            ids: DocumentSlots::new(),
            rows: TermBuffer::with_capacity(0),
        })
    }
}

impl Dictionary for Selected<'_> {
    #[inline]
    fn id(&mut self, token: &str) -> Option<usize> {
        let (slot, _) = self.lookup.get(token)?;
        let (id, fresh) = self.ids.assign(slot);
        if fresh {
            debug_assert_eq!(self.rows.len(), id);
            self.rows.push(token, TermBuilder::default());
        }
        Some(id)
    }

    #[inline]
    fn builder(&mut self, id: usize) -> &mut TermBuilder {
        self.rows.value(id)
    }

    fn entries(self) -> TermBuffer<TermBuilder> {
        self.rows
    }
}

pub(super) struct Local<'a> {
    selection: Option<&'a Selection<'a>>,
    // Only the scratch table for this document uses the faster hasher.
    // IDs follow insertion order, independent of the per-table seed.
    table: HashTable<usize>,
    hash: foldhash::fast::RandomState,
    rows: TermBuffer<TermBuilder>,
}

impl<'a> Local<'a> {
    pub fn new(bytes: usize, selection: Option<&'a Selection<'a>>) -> Self {
        let capacity = (16 + bytes / 24).min(4096);
        let capacity = selection.map_or(capacity, |set| capacity.min(set.words.len()));
        Self {
            selection,
            table: HashTable::with_capacity(capacity),
            hash: Default::default(),
            rows: TermBuffer::with_capacity(capacity),
        }
    }
}

impl Dictionary for Local<'_> {
    #[inline]
    fn id(&mut self, token: &str) -> Option<usize> {
        if let Some(set) = self.selection
            && (!set.mask.may_contain(token.as_bytes()) || !set.words.contains(token))
        {
            return None;
        }
        let rows = &mut self.rows;
        let hash = &self.hash;
        let entry = self.table.entry(
            hash.hash_one(token.as_bytes()),
            |&id| rows.word_bytes(id) == token.as_bytes(),
            |&id| hash.hash_one(rows.word_bytes(id)),
        );
        Some(
            *entry
                .or_insert_with(|| rows.push(token, TermBuilder::default()))
                .get(),
        )
    }

    #[inline]
    fn builder(&mut self, id: usize) -> &mut TermBuilder {
        self.rows.value(id)
    }

    fn entries(self) -> TermBuffer<TermBuilder> {
        self.rows
    }
}

#[cfg(test)]
mod tests {
    use super::{Dictionary, Local};

    quickcheck::quickcheck! {
        fn local_ids_equal_first_occurrence_order(words: Vec<String>, capacity: u16) -> bool {
            let mut table = Local::new(capacity as usize, None);
            let mut seen = Vec::new();
            for word in words.iter().chain(words.iter().rev()) {
                let id = seen.iter().position(|&w| w == word).unwrap_or_else(|| {
                    seen.push(word);
                    seen.len() - 1
                });
                if table.id(word) != Some(id) {
                    return false;
                }
            }
            table.entries().iter().map(|(term, _)| term).eq(seen.into_iter().map(String::as_str))
        }
    }
}
