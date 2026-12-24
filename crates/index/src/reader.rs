use std::{collections::BTreeMap, path::Path};

use repo_reaper_documents::DocumentMetadata;
use repo_reaper_types::{DocId, DocumentField, Term};

use crate::{InvertedIndex, TermDocument};

pub trait PostingList {
    type Iter<'a>: Iterator<Item = (DocId, &'a TermDocument)> + Send
    where
        Self: 'a;

    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn get(&self, doc_id: DocId) -> Option<&TermDocument>;
    fn iter(&self) -> Self::Iter<'_>;

    /// Visit each shared document once, preserving the argument order.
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

pub struct BTreePostingIter<'a>(std::collections::btree_map::Iter<'a, DocId, TermDocument>);

impl<'a> Iterator for BTreePostingIter<'a> {
    type Item = (DocId, &'a TermDocument);

    fn next(&mut self) -> Option<Self::Item> {
        self.0.next().map(|(doc_id, term_doc)| (*doc_id, term_doc))
    }
}

/// A compact, sorted sequence. Bulk builds append, live edits use binary search.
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
    pub fn new(mut postings: Vec<(DocId, TermDocument)>) -> Self {
        postings.sort_by_key(|(doc_id, _)| *doc_id);
        postings.into_iter().collect()
    }

    pub(crate) fn insert(&mut self, id: DocId, entry: TermDocument) {
        repo_reaper_search_kernel::upsert(&mut self.postings, id.as_u32(), entry);
    }

    pub(crate) fn upsert_all(&mut self, additions: Self) {
        for (key, value) in additions.postings {
            repo_reaper_search_kernel::upsert(&mut self.postings, key, value);
        }
    }

    pub(crate) fn discard(&mut self, ids: &std::collections::HashSet<DocId>) {
        self.postings
            .retain(|&(id, _)| !ids.contains(&DocId::from_u32(id)));
    }

    pub(crate) fn remove(&mut self, id: DocId) {
        repo_reaper_search_kernel::remove(&mut self.postings, id.as_u32());
    }

    pub fn len(&self) -> usize {
        self.postings.len()
    }

    pub fn is_empty(&self) -> bool {
        self.postings.is_empty()
    }

    pub fn get(&self, id: &DocId) -> Option<&TermDocument> {
        let key = id.as_u32();
        let at = repo_reaper_search_kernel::lower_bound(&self.postings, key);
        self.postings
            .get(at)
            .filter(|(candidate, _)| *candidate == key)
            .map(|(_, term)| term)
    }

    pub fn contains_key(&self, id: &DocId) -> bool {
        self.get(id).is_some()
    }

    pub fn keys(&self) -> impl Iterator<Item = DocId> + '_ {
        self.postings.iter().map(|(id, _)| DocId::from_u32(*id))
    }

    pub fn values(&self) -> impl Iterator<Item = &TermDocument> {
        self.postings.iter().map(|(_, posting)| posting)
    }
}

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

pub trait RankedIndexReader {
    type Postings<'a>: PostingList + Sync
    where
        Self: 'a;

    fn postings(&self, term: &Term) -> Option<Self::Postings<'_>>;
    fn documents(&self) -> Vec<&DocumentMetadata>;
    fn document(&self, id: DocId) -> Option<&DocumentMetadata>;
    fn doc_id(&self, path: &Path) -> Option<DocId>;
    fn document_norm(&self, doc_id: DocId) -> Option<f64>;
    fn num_docs(&self) -> usize;
    fn avg_doc_length(&self) -> f64;
    fn avg_field_length(&self, field: DocumentField) -> f64;
    fn doc_freq(&self, term: &Term) -> usize;
    fn total_token_count(&self) -> u64;
    fn vocabulary_size(&self) -> usize;
    fn collection_frequency(&self, term: &Term) -> usize;
}

impl RankedIndexReader for InvertedIndex {
    type Postings<'a> = &'a OwnedPostingList;

    fn postings(&self, term: &Term) -> Option<Self::Postings<'_>> {
        InvertedIndex::get_postings(self, term)
    }

    fn documents(&self) -> Vec<&DocumentMetadata> {
        InvertedIndex::documents(self).collect()
    }

    #[inline]
    fn document(&self, id: DocId) -> Option<&DocumentMetadata> {
        InvertedIndex::document(self, id)
    }

    fn doc_id(&self, path: &Path) -> Option<DocId> {
        InvertedIndex::doc_id(self, path)
    }

    fn document_norm(&self, doc_id: DocId) -> Option<f64> {
        InvertedIndex::document_norm(self, doc_id)
    }

    fn num_docs(&self) -> usize {
        InvertedIndex::num_docs(self)
    }

    fn avg_doc_length(&self) -> f64 {
        InvertedIndex::avg_doc_length(self)
    }

    fn avg_field_length(&self, field: DocumentField) -> f64 {
        InvertedIndex::avg_field_length(self, field)
    }

    fn doc_freq(&self, term: &Term) -> usize {
        InvertedIndex::doc_freq(self, term)
    }

    fn total_token_count(&self) -> u64 {
        InvertedIndex::total_token_count(self)
    }

    fn vocabulary_size(&self) -> usize {
        InvertedIndex::vocabulary_size(self)
    }

    fn collection_frequency(&self, term: &Term) -> usize {
        InvertedIndex::collection_frequency(self, term)
    }
}

#[cfg(test)]
mod tests {
    use repo_reaper_types::{DocId, Term};

    use crate::{InvertedIndex, OwnedPostingList, PostingList, RankedIndexReader, TermDocument};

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
    fn in_memory_index_implements_ranked_reader_postings() {
        let index =
            InvertedIndex::from_documents(&[("a.rs", &[("rust", 2)]), ("b.rs", &[("rust", 1)])]);
        let postings = index.postings(&Term("rust".to_string())).unwrap();
        let doc_ids = PostingList::iter(&postings)
            .map(|(doc_id, _)| doc_id)
            .collect::<Vec<_>>();

        assert_eq!(doc_ids, vec![DocId::from_u32(0), DocId::from_u32(1)]);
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
