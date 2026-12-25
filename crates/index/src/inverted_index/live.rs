//! Reverse membership for repeated edits. The initial rows share a
//! vocabulary. A replacement owns its spellings, so rewriting a path
//! repeatedly never appends to a global dictionary.

use std::collections::{HashMap, HashSet};

use repo_reaper_postings::OwnedPostingList;
use repo_reaper_types::{DocId, Term};

use crate::processed::DocumentTerms;

type Postings = HashMap<Term, OwnedPostingList>;

#[derive(Debug, Clone, Default)]
struct Words {
    text: String,
    ends: Vec<usize>,
}

impl Words {
    fn with_capacity(count: usize) -> Self {
        Self {
            text: String::with_capacity(count * 8),
            ends: Vec::with_capacity(count),
        }
    }

    fn push(&mut self, word: &str) {
        self.text.push_str(word);
        self.ends.push(self.text.len());
    }

    fn get(&self, index: usize) -> &str {
        let start = if index == 0 { 0 } else { self.ends[index - 1] };
        &self.text[start..self.ends[index]]
    }
}

#[derive(Debug, Clone, Default)]
struct Row {
    shared: Vec<u32>,
    local: Words,
}

impl Row {
    fn terms<'a>(&'a self, shared: &'a Words) -> impl Iterator<Item = &'a str> {
        self.shared
            .iter()
            .map(move |&id| shared.get(id as usize))
            .chain((0..self.local.ends.len()).map(|id| self.local.get(id)))
    }
}

#[derive(Debug, Clone)]
pub(super) struct LiveRows {
    shared: Words,
    // IDs may have gaps after deletes. Keep the dense prefix bounded
    // by the original document count, even for very large sparse IDs.
    dense: Vec<Row>,
    sparse: HashMap<DocId, Row>,
}

impl LiveRows {
    pub(super) fn new(postings: &Postings, documents: usize) -> Self {
        let mut rows = Self {
            shared: Words::with_capacity(postings.len()),
            dense: vec![Row::default(); documents],
            sparse: HashMap::new(),
        };
        for (term, list) in postings {
            if let Ok(key) = u32::try_from(rows.shared.ends.len()) {
                rows.shared.push(&term.0);
                for id in list.keys() {
                    rows.row(id).shared.push(key);
                }
            } else {
                // A dictionary larger than the compact ID space still works.
                rows.load(term, list);
            }
        }
        rows.shared.text.shrink_to_fit();
        for row in rows.dense.iter_mut().chain(rows.sparse.values_mut()) {
            row.shared.shrink_to_fit();
        }
        rows
    }

    fn row(&mut self, id: DocId) -> &mut Row {
        match self.dense.get_mut(id.as_u32() as usize) {
            Some(row) => row,
            None => self.sparse.entry(id).or_default(),
        }
    }

    fn take(&mut self, id: DocId) -> Row {
        match self.dense.get_mut(id.as_u32() as usize) {
            Some(row) => std::mem::take(row),
            None => self.sparse.remove(&id).unwrap_or_default(),
        }
    }

    pub(super) fn load(&mut self, term: &Term, list: &OwnedPostingList) {
        for id in list.keys() {
            self.row(id).local.push(&term.0);
        }
    }

    pub(super) fn remove(&mut self, postings: &mut Postings, id: DocId) {
        for word in self.take(id).terms(&self.shared) {
            erase(postings, id, word);
        }
    }

    pub(super) fn replace(&mut self, postings: &mut Postings, id: DocId, terms: DocumentTerms) {
        let previous = self.take(id);
        let mut stale: HashSet<_, foldhash::fast::RandomState> =
            previous.terms(&self.shared).collect();
        let mut next = Words::with_capacity(stale.len());
        let mut upsert = |word: &str, posting| {
            stale.remove(word);
            next.push(word);
            let list = match postings.get_mut(word) {
                Some(list) => list,
                None => postings.entry(Term(word.to_owned())).or_default(),
            };
            list.insert(id, posting);
        };
        match terms {
            DocumentTerms::Owned(rows) => {
                for (term, posting) in rows {
                    upsert(&term.0, posting);
                }
            }
            DocumentTerms::Buffered(rows) => rows.for_each(upsert),
        }
        // Upserting a surviving membership avoids moving the tail of the
        // posting list twice. Only absent terms need a separate removal.
        for word in stale {
            erase(postings, id, word);
        }
        if !next.ends.is_empty() {
            if next.ends.len() < next.ends.capacity() / 2 {
                next.text.shrink_to_fit();
                next.ends.shrink_to_fit();
            }
            self.row(id).local = next;
        }
    }
}

fn erase(postings: &mut Postings, id: DocId, word: &str) {
    let list = postings
        .get_mut(word)
        .expect("reverse membership has a posting");
    list.remove(id);
    if list.is_empty() {
        postings.remove(word);
    }
}
