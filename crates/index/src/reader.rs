//! Expose the in-memory index to the rankers.

use std::path::Path;

use repo_reaper_documents::DocumentMetadata;
use repo_reaper_postings::OwnedPostingList;
use repo_reaper_reader::{FeedbackTermSource, RankedIndexReader};
use repo_reaper_types::{DocId, DocumentField, Term};

use crate::InvertedIndex;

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

impl FeedbackTermSource for InvertedIndex {
    fn feedback_terms(&self) -> Vec<&Term> {
        self.postings_iter().map(|(term, _)| term).collect()
    }
}

#[cfg(test)]
mod tests {
    use repo_reaper_postings::PostingList;
    use repo_reaper_reader::RankedIndexReader;
    use repo_reaper_types::{DocId, Term};

    use crate::InvertedIndex;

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
}
