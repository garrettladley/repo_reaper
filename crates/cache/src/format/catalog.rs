//! Document records and page directory in the checksummed footer.

use repo_reaper_documents::DocumentMetadata;
use repo_reaper_types::Term;
use serde::Serialize;

use super::{CacheError, Key, Result, decode, dictionary::Page};

#[derive(Serialize)]
pub(super) struct Catalog<D, T> {
    pub(super) key: Key,
    pub(super) documents: Vec<(D, [u8; 32])>,
    pub(super) pages: Vec<Page<T>>,
}

/// Same wire format as `Catalog`. Decode directly into the storage for
/// the registry and fingerprints so the two can move independently.
pub(super) struct Decoded<K> {
    pub(super) documents: Vec<DocumentMetadata>,
    pub(super) hashes: Vec<(K, [u8; 32])>,
    pub(super) pages: Vec<Page<Term>>,
}

impl<K> Decoded<K> {
    pub(super) fn read(
        data: &[u8],
        expected: &Key,
        key: impl Fn(&DocumentMetadata) -> K,
    ) -> Result<Self> {
        let (stored, data) = postcard::take_from_bytes::<Key>(data)?;
        if stored != *expected {
            return Err(CacheError::Incompatible);
        }
        // A sequence starts with its element count. Each tuple ends with
        // a fixed byte array, which has no length prefix of its own.
        let (count, mut data) = postcard::take_from_bytes::<usize>(data)?;
        if count > data.len() / 32 {
            return Err(CacheError::Invalid);
        }
        // Bound the initial reservation even for a forged count.
        let capacity = count.min(32 * 1024);
        let mut documents = Vec::with_capacity(capacity);
        let mut hashes = Vec::with_capacity(capacity);
        for _ in 0..count {
            let (doc, rest) = postcard::take_from_bytes::<DocumentMetadata>(data)?;
            let (digest, rest) = rest.split_first_chunk::<32>().ok_or(CacheError::Invalid)?;
            hashes.push((key(&doc), *digest));
            documents.push(doc);
            data = rest;
        }
        Ok(Self {
            documents,
            hashes,
            pages: decode(data)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
    use repo_reaper_reader::IndexMode;

    use super::*;

    #[test]
    fn decode_catalog_pairs_without_reordering_or_accepting_truncated_records() {
        let key = Key {
            root: "checkout".into(),
            layout: crate::Layout {
                mode: IndexMode::Lexical,
                respect_gitignore: true,
            },
            tokenizer: 7,
            syntax: false,
        };
        let mut docs = DocumentRegistry::new();
        for i in 0..130u8 {
            docs.insert_or_update(
                format!("source/{i:03}/λ.rs").into(),
                usize::from(i),
                u64::from(i),
            );
        }
        let documents = docs
            .documents_iter()
            .map(|(id, doc)| (doc, [id.as_u32() as u8; 32]))
            .collect();
        let mut bytes = postcard::to_stdvec(&Catalog::<_, Term> {
            key: key.clone(),
            documents,
            pages: vec![],
        })
        .unwrap();
        let parsed = Decoded::read(&bytes, &key, |doc| doc.id).unwrap();
        assert!(parsed.pages.is_empty());
        assert!(parsed.documents.iter().eq(docs.iter()));
        assert_eq!(parsed.hashes.len(), docs.len());
        for (i, (id, hash)) in parsed.hashes.iter().enumerate() {
            assert_eq!(id.as_u32() as usize, i);
            assert_eq!(*hash, [i as u8; 32]);
        }
        for end in (0..128).chain(bytes.len() - 128..bytes.len()) {
            assert!(Decoded::read(&bytes[..end], &key, |doc| doc.id).is_err());
        }
        bytes.push(0);
        assert!(Decoded::read(&bytes, &key, |doc| doc.id).is_err());
        let mut forged = postcard::to_stdvec(&key).unwrap();
        forged.extend(postcard::to_stdvec(&usize::MAX).unwrap());
        assert!(matches!(
            Decoded::read(&forged, &key, |doc| doc.id),
            Err(CacheError::Invalid)
        ));
    }
}
