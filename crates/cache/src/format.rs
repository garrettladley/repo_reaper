//! A snapshot contains term blocks, dictionary pages, a catalog, then the catalog length and checksum.
//! A reader keeps one open file handle across lookup and decoding. Writers replace
//! the file as a unit, so a concurrent reader can finish on its original version.

mod dictionary;
mod writer;

use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::Path,
};

use dictionary::{Dictionary, Page};
use repo_reaper_documents::{DocumentMetadata, DocumentRegistry};
use repo_reaper_index::{IndexMode, InvertedIndex, OwnedPostingList, PostingOverlay};
use repo_reaper_tokenizer::Config;
use repo_reaper_types::Term;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
pub(super) use writer::write;

use super::{CacheError, Delta, Fingerprints, Key};

const NAME: &str = "ranked.rr";
const MAGIC: &[u8; 8] = b"RRIDX008";
const FOOTER: u64 = 8 + 32;
type Result<T> = std::result::Result<T, CacheError>;

#[derive(Serialize, Deserialize)]
struct Block<T> {
    term: T,
    end: u64,
    digest: [u8; 16],
}

#[derive(Serialize, Deserialize)]
struct Catalog<D, T> {
    key: Key,
    documents: Vec<(D, [u8; 32])>,
    pages: Vec<Page<T>>,
}

pub(super) struct Snapshot {
    reader: BufReader<File>,
    dictionary: Dictionary,
    documents: DocumentRegistry,
}

fn digest(bytes: &[u8]) -> [u8; 16] {
    let mut out = [0; 16];
    out.copy_from_slice(&blake3::hash(bytes).as_bytes()[..16]);
    out
}

fn decode<T: DeserializeOwned>(bytes: &[u8]) -> Result<T> {
    let (data, tail) = postcard::take_from_bytes(bytes)?;
    if !tail.is_empty() {
        return Err(CacheError::Invalid);
    }
    Ok(data)
}

fn read_chunk(reader: &mut impl Read, length: u64, buffer: &mut Vec<u8>) -> Result<()> {
    let length = usize::try_from(length).map_err(|_| CacheError::Invalid)?;
    buffer.clear();
    buffer
        .try_reserve(length)
        .map_err(|_| CacheError::Invalid)?;
    buffer.resize(length, 0);
    reader.read_exact(buffer)?;
    Ok(())
}

impl Snapshot {
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "rr.cache.open", skip_all)
    )]
    pub fn open<K, H: FromIterator<(K, [u8; 32])>>(
        directory: &Path,
        expected: &Key,
        key: impl Fn(&DocumentMetadata) -> K,
    ) -> Result<(Self, H)> {
        let mut file = File::open(directory.join(NAME))?;
        let mut magic = [0; 8];
        file.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(CacheError::Invalid);
        }
        let footer = file.seek(SeekFrom::End(-(FOOTER as i64)))?;
        let mut length = [0; 8];
        file.read_exact(&mut length)?;
        let length = u64::from_le_bytes(length);
        let start = footer.checked_sub(length).ok_or(CacheError::Invalid)?;
        if start < MAGIC.len() as u64 {
            return Err(CacheError::Invalid);
        }
        let mut hash = [0; 32];
        file.read_exact(&mut hash)?;
        file.seek(SeekFrom::Start(start))?;
        let mut data = Vec::new();
        read_chunk(&mut file, length, &mut data)?;
        if &hash != blake3::hash(&data).as_bytes() {
            return Err(CacheError::Invalid);
        }
        let catalog: Catalog<DocumentMetadata, Term> = decode(&data)?;
        if catalog.key != *expected {
            return Err(CacheError::Incompatible);
        }
        let dictionary = Dictionary::new(catalog.pages, start)?;
        let hashes = catalog
            .documents
            .iter()
            .map(|(doc, hash)| (key(doc), *hash))
            .collect();
        let documents =
            DocumentRegistry::from_records(catalog.documents.into_iter().map(|(doc, _)| doc))
                .ok_or(CacheError::Invalid)?;
        Ok((
            Self {
                reader: BufReader::new(file),
                dictionary,
                documents,
            },
            hashes,
        ))
    }

    /// Update the entire catalog but decode only the requested posting lists.
    pub fn project(
        self,
        terms: &HashSet<&Term>,
        delta: Delta,
        config: &Config,
        mode: IndexMode,
    ) -> Result<(InvertedIndex, Projection)> {
        drop(delta.current);
        let (mut index, overlay) = InvertedIndex::project_changes(
            self.documents,
            &delta.removed,
            delta.changed,
            config,
            mode,
        );
        let mut projection = Projection {
            reader: self.reader,
            dictionary: self.dictionary,
            buffer: Vec::new(),
            overlay,
        };
        projection.include(&mut index, terms.iter().copied())?;
        Ok((index, projection))
    }

    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.cache.read", skip_all, fields(pages = self.dictionary.page_count())))]
    pub fn read(mut self) -> Result<InvertedIndex> {
        let mut index = InvertedIndex::from_parts(
            HashMap::with_capacity(self.dictionary.capacity()),
            self.documents,
        );
        let mut buffer = Vec::new();
        let mut start = MAGIC.len() as u64;
        for n in 0..self.dictionary.page_count() {
            let blocks = self.dictionary.read(n, &mut self.reader, &mut buffer)?;
            self.reader.seek(SeekFrom::Start(start))?;
            for block in blocks {
                let list = read_list(&mut self.reader, &mut buffer, &block, start)?;
                if !index.load_term(block.term, list) {
                    return Err(CacheError::Invalid);
                }
                start = block.end;
            }
        }
        Ok(index)
    }
}

fn read_list(
    reader: &mut BufReader<File>,
    buffer: &mut Vec<u8>,
    block: &Block<Term>,
    start: u64,
) -> Result<OwnedPostingList> {
    read_chunk(reader, block.end - start, buffer)?;
    if block.digest != digest(buffer) {
        return Err(CacheError::Invalid);
    }
    let list: OwnedPostingList = decode(buffer)?;
    if list.is_empty() {
        return Err(CacheError::Invalid);
    }
    Ok(list)
}

pub(super) struct Projection {
    reader: BufReader<File>,
    dictionary: Dictionary,
    buffer: Vec<u8>,
    overlay: PostingOverlay,
}

impl Projection {
    /// Block terms are strictly increasing. Avoid scanning the dictionary
    /// per query and keep a decoded list across requests for the same term.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "rr.cache.project", skip_all)
    )]
    pub fn include<'a>(
        &mut self,
        index: &mut InvertedIndex,
        terms: impl Iterator<Item = &'a Term>,
    ) -> Result<()> {
        for term in terms {
            if index.get_postings(term).is_some() {
                continue;
            }
            let base = if let Some((start, block)) =
                self.dictionary
                    .lookup(term, &mut self.reader, &mut self.buffer)?
            {
                self.reader.seek(SeekFrom::Start(start))?;
                Some(read_list(&mut self.reader, &mut self.buffer, block, start)?)
            } else {
                None
            };
            if let Some(list) = self.overlay.resolve(term, base)
                && !index.load_term(term.clone(), list)
            {
                return Err(CacheError::Invalid);
            }
        }
        #[cfg(feature = "tracing")]
        tracing::info!(blocks = index.vocabulary_size(), "resident term blocks");
        Ok(())
    }
}
