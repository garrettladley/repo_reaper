use std::collections::BTreeMap;

use repo_reaper_types::DocId;

use crate::TermDocument;

/// The documents that contain one term, with that term's counts in each.
///
/// Document IDs are unique and [`iter`](Self::iter) yields them in ascending order. Scoring code is
/// generic over this trait, so it runs on an [`OwnedPostingList`], a `BTreeMap` or a reference to either.
///
/// ```
/// use std::collections::BTreeMap;
///
/// use repo_reaper_postings::{OwnedPostingList, PostingList, TermDocument};
/// use repo_reaper_types::DocId;
///
/// fn occurrences(list: &impl PostingList) -> usize {
///     list.iter().map(|(_, posting)| posting.term_freq()).sum()
/// }
///
/// let tree = BTreeMap::from([
///     (DocId::from_u32(2), TermDocument::unfielded(50, 4)),
///     (DocId::from_u32(9), TermDocument::unfielded(30, 1)),
/// ]);
/// assert_eq!(occurrences(&tree), 5);
///
/// let list: OwnedPostingList = tree.into_iter().collect();
/// assert_eq!(occurrences(&list), 5);
/// ```
pub trait PostingList {
    /// Borrowing iterator over the postings, in ascending document ID order.
    ///
    /// ```
    /// # use repo_reaper_postings::{PostingList, OwnedPostingList, TermDocument};
    /// # use repo_reaper_types::DocId;
    ///
    /// fn first_id<'a, P: PostingList>(mut rows: P::Iter<'a>) -> Option<DocId> {
    ///     rows.next().map(|(id, _)| id)
    /// }
    ///
    /// let list = OwnedPostingList::new(vec![
    ///     (DocId::from_u32(9), TermDocument::unfielded(30, 1)),
    ///     (DocId::from_u32(2), TermDocument::unfielded(50, 4)),
    /// ]);
    ///
    /// assert_eq!(first_id::<OwnedPostingList>(list.iter()), Some(DocId::from_u32(2)));
    /// ```
    type Iter<'a>: Iterator<Item = (DocId, &'a TermDocument)> + Send
    where
        Self: 'a;

    /// Returns the number of documents that contain the term, not its number of occurrences.
    ///
    /// ```
    /// # use repo_reaper_postings::{PostingList, OwnedPostingList, TermDocument};
    /// # use repo_reaper_types::DocId;
    ///
    /// let list = OwnedPostingList::new(vec![(DocId::from_u32(2), TermDocument::unfielded(50, 4))]);
    /// assert_eq!(PostingList::len(&list), 1);
    /// ```
    fn len(&self) -> usize;
    /// Returns whether no document contains the term.
    ///
    /// ```
    /// # use repo_reaper_postings::{PostingList, OwnedPostingList, TermDocument};
    /// # use repo_reaper_types::DocId;
    ///
    /// let mut list = OwnedPostingList::default();
    /// assert!(PostingList::is_empty(&list));
    ///
    /// list.insert(DocId::from_u32(2), TermDocument::unfielded(50, 4));
    /// assert!(!PostingList::is_empty(&list));
    /// ```
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Returns the posting for `doc_id`, or `None` if that document lacks the term.
    ///
    /// ```
    /// # use repo_reaper_postings::{PostingList, OwnedPostingList, TermDocument};
    /// # use repo_reaper_types::DocId;
    ///
    /// let list = OwnedPostingList::new(vec![(DocId::from_u32(2), TermDocument::unfielded(50, 4))]);
    /// let posting = PostingList::get(&list, DocId::from_u32(2));
    /// assert_eq!(posting.map(TermDocument::term_freq), Some(4));
    /// assert_eq!(PostingList::get(&list, DocId::from_u32(3)), None);
    /// ```
    fn get(&self, doc_id: DocId) -> Option<&TermDocument>;
    /// Iterates over the postings in ascending document ID order.
    ///
    /// ```
    /// # use repo_reaper_postings::{PostingList, OwnedPostingList, TermDocument};
    /// # use repo_reaper_types::DocId;
    /// let list = OwnedPostingList::new(vec![
    ///     (DocId::from_u32(9), TermDocument::unfielded(30, 1)),
    ///     (DocId::from_u32(2), TermDocument::unfielded(50, 4)),
    /// ]);
    ///
    /// let rows: Vec<_> = list.iter().map(|(id, posting)| (id.as_u32(), posting.term_freq())).collect();
    /// assert_eq!(rows, [(2, 4), (9, 1)]);
    /// ```
    fn iter(&self) -> Self::Iter<'_>;

    /// Visits each document in both lists once, in ascending ID order.
    ///
    /// `visit` receives the document ID, the posting from `self`, then the posting from `other`. The
    /// default looks up each document of the shorter list in the longer one.
    ///
    /// ```
    /// # use repo_reaper_postings::{PostingList, OwnedPostingList, TermDocument};
    /// # use repo_reaper_types::DocId;
    ///
    /// let posting = |frequency| TermDocument::unfielded(50, frequency);
    /// let parse: OwnedPostingList =
    ///     [1, 4, 7].map(|id| (DocId::from_u32(id), posting(1))).into_iter().collect();
    /// let error: OwnedPostingList =
    ///     [4, 7, 8].map(|id| (DocId::from_u32(id), posting(3))).into_iter().collect();
    ///
    /// let mut shared = Vec::new();
    /// parse.for_each_common(&error, |id, a, b| {
    ///     shared.push((id.as_u32(), a.term_freq(), b.term_freq()));
    /// });
    /// assert_eq!(shared, [(4, 1, 3), (7, 1, 3)]);
    /// ```
    fn for_each_common(
        &self,
        other: &Self,
        visit: impl FnMut(DocId, &TermDocument, &TermDocument),
    ) {
        common_by_lookup(self, other, visit);
    }
}

fn common_by_lookup<P: PostingList + ?Sized>(
    a: &P,
    b: &P,
    mut visit: impl FnMut(DocId, &TermDocument, &TermDocument),
) {
    if a.len() <= b.len() {
        for (id, x) in a.iter() {
            if let Some(y) = b.get(id) {
                visit(id, x, y);
            }
        }
    } else {
        for (id, y) in b.iter() {
            if let Some(x) = a.get(id) {
                visit(id, x, y);
            }
        }
    }
}

/// Iterator over a `BTreeMap` posting list, in ascending document ID order.
///
/// [`PostingList::iter`] creates it.
///
/// ```
/// use std::collections::BTreeMap;
///
/// use repo_reaper_postings::{BTreePostingIter, PostingList, TermDocument};
/// use repo_reaper_types::DocId;
///
/// let tree = BTreeMap::from([
///     (DocId::from_u32(9), TermDocument::unfielded(30, 1)),
///     (DocId::from_u32(2), TermDocument::unfielded(50, 4)),
/// ]);
/// let rows: BTreePostingIter<'_> = PostingList::iter(&tree);
/// assert_eq!(rows.map(|(id, _)| id.as_u32()).collect::<Vec<_>>(), [2, 9]);
/// ```
pub struct BTreePostingIter<'a>(std::collections::btree_map::Iter<'a, DocId, TermDocument>);

impl<'a> Iterator for BTreePostingIter<'a> {
    type Item = (DocId, &'a TermDocument);

    fn next(&mut self) -> Option<Self::Item> {
        self.0.next().map(|(doc_id, term_doc)| (*doc_id, term_doc))
    }
}

/// A compact, sorted sequence. Bulk builds append, live edits use binary search.
///
/// Each document ID appears once. Deserializing fails if the IDs repeat or are out of order.
/// Collecting accepts any order and keeps the last posting for a repeated ID, but each ID that
/// arrives out of order shifts the ones after it. [`OwnedPostingList::new`] sorts first.
///
/// ```
/// use repo_reaper_postings::{OwnedPostingList, TermDocument};
/// use repo_reaper_types::DocId;
///
/// let mut list: OwnedPostingList = (0..3)
///     .map(|id| (DocId::from_u32(id), TermDocument::unfielded(50, 1)))
///     .collect();
/// list.remove(DocId::from_u32(1));
/// list.insert(DocId::from_u32(7), TermDocument::unfielded(20, 2));
///
/// let ids: Vec<_> = list.keys().map(DocId::as_u32).collect();
/// assert_eq!(ids, [0, 2, 7]);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct OwnedPostingList {
    #[serde(deserialize_with = "read_ordered")]
    postings: Vec<(u32, TermDocument)>,
}

fn read_ordered<'de, D: serde::Deserializer<'de>>(
    reader: D,
) -> Result<Vec<(u32, TermDocument)>, D::Error> {
    use serde::{Deserialize, de::Error};
    let rows = Vec::<(u32, TermDocument)>::deserialize(reader)?;
    if rows.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
        return Err(D::Error::custom("unordered or duplicate posting IDs"));
    }
    Ok(rows)
}

impl Default for OwnedPostingList {
    fn default() -> Self {
        // A large fraction of the vocabulary occurs in just one document.
        Self {
            postings: Vec::with_capacity(1),
        }
    }
}

impl FromIterator<(DocId, TermDocument)> for OwnedPostingList {
    fn from_iter<I: IntoIterator<Item = (DocId, TermDocument)>>(values: I) -> Self {
        let entries = values.into_iter();
        let mut list = Self {
            postings: Vec::with_capacity(entries.size_hint().0),
        };
        for (id, entry) in entries {
            list.insert(id, entry);
        }
        list
    }
}

impl OwnedPostingList {
    /// Builds a list from postings in any order, sorting them by document ID.
    ///
    /// If an ID repeats, its last posting in `postings` wins.
    ///
    /// ```
    /// # use repo_reaper_postings::{OwnedPostingList, TermDocument};
    /// # use repo_reaper_types::DocId;
    ///
    /// let list = OwnedPostingList::new(vec![
    ///     (DocId::from_u32(9), TermDocument::unfielded(30, 1)),
    ///     (DocId::from_u32(2), TermDocument::unfielded(50, 4)),
    ///     (DocId::from_u32(9), TermDocument::unfielded(30, 6)),
    /// ]);
    /// let rows: Vec<_> = list.keys().zip(list.values()).collect();
    /// assert_eq!(rows, [
    ///     (DocId::from_u32(2), &TermDocument::unfielded(50, 4)),
    ///     (DocId::from_u32(9), &TermDocument::unfielded(30, 6)),
    /// ]);
    /// ```
    pub fn new(mut postings: Vec<(DocId, TermDocument)>) -> Self {
        postings.sort_by_key(|(doc_id, _)| *doc_id);
        postings.into_iter().collect()
    }

    /// Adds the posting for `id`, replacing any posting it already has.
    ///
    /// An ID above every other appends in constant time. Any other new ID shifts the postings after it.
    ///
    /// ```
    /// # use repo_reaper_postings::{OwnedPostingList, TermDocument};
    /// # use repo_reaper_types::DocId;
    ///
    /// let id = DocId::from_u32(2);
    /// let mut list = OwnedPostingList::default();
    /// list.insert(id, TermDocument::unfielded(50, 4));
    /// list.insert(id, TermDocument::unfielded(51, 5));
    ///
    /// assert_eq!(list.len(), 1);
    /// assert_eq!(list.get(&id), Some(&TermDocument::unfielded(51, 5)));
    /// ```
    pub fn insert(&mut self, id: DocId, entry: TermDocument) {
        repo_reaper_search_kernel::upsert(&mut self.postings, id.as_u32(), entry);
    }

    /// Inserts every posting from `additions`, which win where both lists hold a document.
    ///
    /// ```
    /// # use repo_reaper_postings::{OwnedPostingList, TermDocument};
    /// # use repo_reaper_types::DocId;
    /// let mut list = OwnedPostingList::new(vec![
    ///     (DocId::from_u32(9), TermDocument::unfielded(30, 1)),
    ///     (DocId::from_u32(2), TermDocument::unfielded(50, 4)),
    /// ]);
    ///
    /// list.upsert_all(OwnedPostingList::new(vec![
    ///     (DocId::from_u32(5), TermDocument::unfielded(10, 2)),
    ///     (DocId::from_u32(9), TermDocument::unfielded(31, 3)),
    /// ]));
    ///
    /// let frequencies: Vec<_> = list.values().map(TermDocument::term_freq).collect();
    /// assert_eq!(frequencies, [4, 2, 3]); // documents 2, 5 and 9
    /// ```
    pub fn upsert_all(&mut self, additions: Self) {
        for (key, value) in additions.postings {
            repo_reaper_search_kernel::upsert(&mut self.postings, key, value);
        }
    }

    /// Removes every document in `ids` in one pass. IDs absent from the list are ignored.
    ///
    /// ```
    /// # use std::collections::HashSet;
    /// # use repo_reaper_postings::{OwnedPostingList, TermDocument};
    /// # use repo_reaper_types::DocId;
    /// let mut list = OwnedPostingList::new(vec![
    ///     (DocId::from_u32(9), TermDocument::unfielded(30, 1)),
    ///     (DocId::from_u32(2), TermDocument::unfielded(50, 4)),
    /// ]);
    ///
    /// list.discard(&HashSet::from([DocId::from_u32(2), DocId::from_u32(100)]));
    /// assert_eq!(list.keys().collect::<Vec<_>>(), [DocId::from_u32(9)]);
    /// ```
    pub fn discard(&mut self, ids: &std::collections::HashSet<DocId>) {
        self.postings
            .retain(|&(id, _)| !ids.contains(&DocId::from_u32(id)));
    }

    /// Removes the posting for `id`, or does nothing if there is none.
    ///
    /// Use [`discard`](Self::discard) to remove many documents without shifting the rest each time.
    ///
    /// ```
    /// # use repo_reaper_postings::{OwnedPostingList, TermDocument};
    /// # use repo_reaper_types::DocId;
    /// let mut list = OwnedPostingList::new(vec![
    ///     (DocId::from_u32(9), TermDocument::unfielded(30, 1)),
    ///     (DocId::from_u32(2), TermDocument::unfielded(50, 4)),
    /// ]);
    ///
    /// list.remove(DocId::from_u32(2));
    /// list.remove(DocId::from_u32(3));
    /// assert_eq!(list.keys().collect::<Vec<_>>(), [DocId::from_u32(9)]);
    /// ```
    pub fn remove(&mut self, id: DocId) {
        repo_reaper_search_kernel::remove(&mut self.postings, id.as_u32());
    }

    /// Returns the number of documents that contain the term, not its number of occurrences.
    ///
    /// ```
    /// # use repo_reaper_postings::{OwnedPostingList, TermDocument};
    /// # use repo_reaper_types::DocId;
    /// let list = OwnedPostingList::new(vec![
    ///     (DocId::from_u32(9), TermDocument::unfielded(30, 1)),
    ///     (DocId::from_u32(2), TermDocument::unfielded(50, 4)),
    /// ]);
    ///
    /// assert_eq!(list.len(), 2);
    /// ```
    pub fn len(&self) -> usize {
        self.postings.len()
    }

    /// Returns whether no document contains the term.
    ///
    /// ```
    /// # use repo_reaper_postings::{OwnedPostingList, TermDocument};
    /// # use repo_reaper_types::DocId;
    ///
    /// let id = DocId::from_u32(2);
    /// let mut list = OwnedPostingList::new(vec![(id, TermDocument::unfielded(50, 4))]);
    /// assert!(!list.is_empty());
    ///
    /// list.remove(id);
    /// assert!(list.is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.postings.is_empty()
    }

    /// Returns the posting for `id` by binary search, or `None` if that document lacks the term.
    ///
    /// ```
    /// # use repo_reaper_postings::{OwnedPostingList, TermDocument};
    /// # use repo_reaper_types::DocId;
    /// let list = OwnedPostingList::new(vec![
    ///     (DocId::from_u32(9), TermDocument::unfielded(30, 1)),
    ///     (DocId::from_u32(2), TermDocument::unfielded(50, 4)),
    /// ]);
    ///
    /// assert_eq!(list.get(&DocId::from_u32(9)), Some(&TermDocument::unfielded(30, 1)));
    /// assert_eq!(list.get(&DocId::from_u32(3)), None);
    /// ```
    pub fn get(&self, id: &DocId) -> Option<&TermDocument> {
        let key = id.as_u32();
        let at = repo_reaper_search_kernel::lower_bound(&self.postings, key);
        self.postings
            .get(at)
            .filter(|(candidate, _)| *candidate == key)
            .map(|(_, term)| term)
    }

    /// Returns whether document `id` contains the term, by binary search.
    ///
    /// ```
    /// # use repo_reaper_postings::{OwnedPostingList, TermDocument};
    /// # use repo_reaper_types::DocId;
    /// let list = OwnedPostingList::new(vec![
    ///     (DocId::from_u32(9), TermDocument::unfielded(30, 1)),
    ///     (DocId::from_u32(2), TermDocument::unfielded(50, 4)),
    /// ]);
    ///
    /// assert!(list.contains_key(&DocId::from_u32(2)));
    /// assert!(!list.contains_key(&DocId::from_u32(3)));
    /// ```
    pub fn contains_key(&self, id: &DocId) -> bool {
        self.get(id).is_some()
    }

    /// Iterates over the document IDs in ascending order.
    ///
    /// ```
    /// # use repo_reaper_postings::{OwnedPostingList, TermDocument};
    /// # use repo_reaper_types::DocId;
    /// let list = OwnedPostingList::new(vec![
    ///     (DocId::from_u32(9), TermDocument::unfielded(30, 1)),
    ///     (DocId::from_u32(2), TermDocument::unfielded(50, 4)),
    /// ]);
    ///
    /// assert_eq!(list.keys().map(DocId::as_u32).collect::<Vec<_>>(), [2, 9]);
    /// ```
    pub fn keys(&self) -> impl Iterator<Item = DocId> + '_ {
        self.postings.iter().map(|(id, _)| DocId::from_u32(*id))
    }

    /// Iterates over the postings in ascending order of their document IDs.
    ///
    /// ```
    /// # use repo_reaper_postings::{OwnedPostingList, TermDocument};
    /// # use repo_reaper_types::DocId;
    /// let list = OwnedPostingList::new(vec![
    ///     (DocId::from_u32(9), TermDocument::unfielded(30, 1)),
    ///     (DocId::from_u32(2), TermDocument::unfielded(50, 4)),
    /// ]);
    ///
    /// let lengths: Vec<_> = list.values().map(TermDocument::length).collect();
    /// assert_eq!(lengths, [50, 30]);
    /// ```
    pub fn values(&self) -> impl Iterator<Item = &TermDocument> {
        self.postings.iter().map(|(_, posting)| posting)
    }
}

/// Iterator over an [`OwnedPostingList`], in ascending document ID order.
///
/// [`PostingList::iter`] or a `for` loop over `&list` creates it. Its size hint is exact.
///
/// ```
/// use repo_reaper_postings::{OwnedPostingIter, OwnedPostingList, TermDocument};
/// use repo_reaper_types::DocId;
///
/// let list = OwnedPostingList::new(vec![
///     (DocId::from_u32(9), TermDocument::unfielded(30, 1)),
///     (DocId::from_u32(2), TermDocument::unfielded(50, 4)),
/// ]);
///
/// let mut rows: OwnedPostingIter<'_> = (&list).into_iter();
/// assert_eq!(rows.size_hint(), (2, Some(2)));
/// assert_eq!(rows.next(), Some((DocId::from_u32(2), &TermDocument::unfielded(50, 4))));
/// ```
pub struct OwnedPostingIter<'a>(std::slice::Iter<'a, (u32, TermDocument)>);

impl<'a> Iterator for OwnedPostingIter<'a> {
    type Item = (DocId, &'a TermDocument);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.0
            .next()
            .map(|(id, posting)| (DocId::from_u32(*id), posting))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}

impl<'a> IntoIterator for &'a OwnedPostingList {
    type Item = (DocId, &'a TermDocument);
    type IntoIter = OwnedPostingIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        OwnedPostingIter(self.postings.iter())
    }
}

impl PostingList for OwnedPostingList {
    type Iter<'a> = OwnedPostingIter<'a>;

    fn len(&self) -> usize {
        self.len()
    }

    fn get(&self, id: DocId) -> Option<&TermDocument> {
        self.get(&id)
    }

    fn iter(&self) -> Self::Iter<'_> {
        self.into_iter()
    }

    fn for_each_common(
        &self,
        other: &Self,
        mut visit: impl FnMut(DocId, &TermDocument, &TermDocument),
    ) {
        let (a, b) = (&self.postings, &other.postings);
        // A rare term should not force a scan of a much longer list.
        if a.len().min(b.len()).saturating_mul(8) < a.len().max(b.len()) {
            return common_by_lookup(self, other, visit);
        }
        let mut offsets = (0, 0);
        loop {
            let (i, j) = repo_reaper_search_kernel::next_common(a, b, offsets.0, offsets.1);
            let (Some(x), Some(y)) = (a.get(i), b.get(j)) else {
                break;
            };
            visit(DocId::from_u32(x.0), &x.1, &y.1);
            offsets = (i + 1, j + 1);
        }
    }
}

impl<P: PostingList> PostingList for &P {
    type Iter<'a>
        = P::Iter<'a>
    where
        Self: 'a;

    fn len(&self) -> usize {
        P::len(self)
    }

    fn get(&self, id: DocId) -> Option<&TermDocument> {
        P::get(self, id)
    }

    fn iter(&self) -> Self::Iter<'_> {
        P::iter(self)
    }

    fn for_each_common(
        &self,
        other: &Self,
        visit: impl FnMut(DocId, &TermDocument, &TermDocument),
    ) {
        P::for_each_common(self, other, visit);
    }
}

impl PostingList for BTreeMap<DocId, TermDocument> {
    type Iter<'a>
        = BTreePostingIter<'a>
    where
        Self: 'a;

    fn len(&self) -> usize {
        BTreeMap::len(self)
    }

    fn get(&self, doc_id: DocId) -> Option<&TermDocument> {
        BTreeMap::get(self, &doc_id)
    }

    fn iter(&self) -> Self::Iter<'_> {
        BTreePostingIter(BTreeMap::iter(self))
    }
}

#[cfg(test)]
mod tests {
    use repo_reaper_types::DocId;

    use crate::{OwnedPostingList, PostingList, TermDocument};

    fn shared<P: PostingList>(a: &P, b: &P) -> Vec<(DocId, usize, usize)> {
        let mut rows = Vec::new();
        a.for_each_common(b, |id, x, y| rows.push((id, x.term_freq(), y.term_freq())));
        rows
    }

    fn sample(ids: &[u8], n: usize) -> std::collections::BTreeMap<DocId, TermDocument> {
        ids.iter()
            .map(|&id| {
                let key = if id == 255 {
                    u32::MAX
                } else {
                    u32::from(id % 64)
                };
                (DocId::from_u32(key), TermDocument::unfielded(4, n))
            })
            .collect()
    }

    quickcheck::quickcheck! {
        fn common_documents_preserve_both_postings(left: Vec<u8>, right: Vec<u8>) -> bool {
            let a = sample(&left, 1);
            let b = sample(&right, 2);
            let expected: Vec<_> = a.keys().filter(|k| b.contains_key(k)).map(|&k| (k, 1, 2)).collect();
            let tree = shared(&a, &b);
            let a: OwnedPostingList = a.into_iter().collect();
            let b: OwnedPostingList = b.into_iter().collect();
            tree == expected && shared(&a, &b) == expected && shared(&&a, &&b) == expected
        }
    }

    #[test]
    fn common_documents_cover_skew_and_extreme_ids() {
        let dense: OwnedPostingList = sample(&(0..=255).collect::<Vec<_>>(), 1)
            .into_iter()
            .collect();
        let few: OwnedPostingList = sample(&[0, 255], 2).into_iter().collect();
        let keys = [DocId::from_u32(0), DocId::from_u32(u32::MAX)];
        assert_eq!(shared(&dense, &few), keys.map(|id| (id, 1, 2)));
        assert_eq!(shared(&few, &dense), keys.map(|id| (id, 2, 1)));
        assert_eq!(shared(&few, &few), keys.map(|id| (id, 2, 2)));
    }

    #[test]
    fn owned_posting_list_supports_sorted_lookup_and_iteration() {
        let postings = OwnedPostingList::new(vec![
            (DocId::from_u32(9), TermDocument::unfielded(3, 1)),
            (DocId::from_u32(2), TermDocument::unfielded(5, 2)),
        ]);
        let doc_ids = postings
            .iter()
            .map(|(doc_id, _)| doc_id)
            .collect::<Vec<_>>();

        assert_eq!(doc_ids, vec![DocId::from_u32(2), DocId::from_u32(9)]);
        assert_eq!(postings.get(&DocId::from_u32(2)).unwrap().term_freq(), 2);
    }

    #[test]
    fn wire_format_preserves_lookup_invariant() {
        let posting = TermDocument::unfielded(3, 1);
        for ids in [[1u32, 1], [2, 1], [u32::MAX, 0]] {
            let wire = serde_json::json!({"postings": ids.map(|id| (id, &posting))});
            assert!(serde_json::from_value::<OwnedPostingList>(wire).is_err());
        }
        let ordered = OwnedPostingList::new(vec![
            (DocId::from_u32(u32::MAX), posting.clone()),
            (DocId::from_u32(0), posting),
        ]);
        let bytes = serde_json::to_vec(&ordered).unwrap();
        assert_eq!(
            serde_json::from_slice::<OwnedPostingList>(&bytes).unwrap(),
            ordered
        );
    }
}
