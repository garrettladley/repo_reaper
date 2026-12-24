//! Assign document-local IDs in first-occurrence order, including when
//! the caller supplies an unordered vocabulary shared by every document.

use std::collections::HashSet;

use indexmap::IndexMap;
use repo_reaper_search_kernel::{DocumentSlots, MAX_QUERY_TERMS, QueryTerms, TermMask};
use repo_reaper_types::Term;

use crate::posting::TermBuilder;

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
    fn entries(self) -> impl Iterator<Item = (Term, TermBuilder)>;
}

pub(super) struct Selected<'a> {
    lookup: &'a QueryTerms<'a>,
    ids: DocumentSlots,
    rows: Vec<(Term, TermBuilder)>,
}

impl<'a> Selected<'a> {
    pub fn new(selection: &'a Selection<'a>) -> Option<Self> {
        Some(Self {
            lookup: selection.small.as_ref()?,
            ids: DocumentSlots::new(),
            rows: Vec::new(),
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
            self.rows
                .push((Term(token.to_owned()), TermBuilder::default()));
        }
        Some(id)
    }

    #[inline]
    fn builder(&mut self, id: usize) -> &mut TermBuilder {
        &mut self.rows[id].1
    }

    fn entries(self) -> impl Iterator<Item = (Term, TermBuilder)> {
        self.rows.into_iter()
    }
}

pub(super) struct Local<'a> {
    selection: Option<&'a Selection<'a>>,
    // Only the scratch table for this document uses the faster hasher.
    // IDs follow insertion order, independent of the per-table seed.
    rows: IndexMap<Term, TermBuilder, foldhash::fast::RandomState>,
}

impl<'a> Local<'a> {
    pub fn new(bytes: usize, selection: Option<&'a Selection<'a>>) -> Self {
        let capacity = (16 + bytes / 24).min(4096);
        let capacity = selection.map_or(capacity, |set| capacity.min(set.words.len()));
        Self {
            selection,
            rows: IndexMap::with_capacity_and_hasher(capacity, Default::default()),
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
        Some(self.rows.get_index_of(token).unwrap_or_else(|| {
            self.rows
                .insert_full(Term(token.to_owned()), TermBuilder::default())
                .0
        }))
    }

    #[inline]
    fn builder(&mut self, id: usize) -> &mut TermBuilder {
        &mut self.rows[id]
    }

    fn entries(self) -> impl Iterator<Item = (Term, TermBuilder)> {
        self.rows.into_iter()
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
            table.entries().map(|(term, _)| term.0).eq(seen.into_iter().cloned())
        }
    }
}
