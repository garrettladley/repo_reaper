//! A snapshot contains term blocks, a catalog, then the catalog length and checksum.
//! A reader keeps one open file handle across lookup and decoding. Writers replace
//! the file as a unit, so a concurrent reader can finish on its original version.

use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};

use repo_reaper_documents::{DocumentCatalog, DocumentMetadata, DocumentRegistry};
use repo_reaper_index::{InvertedIndex, OwnedPostingList};
use repo_reaper_types::Term;
use serde::{Deserialize, Serialize, de::DeserializeOwned};

use super::{CacheError, Fingerprints, Key};

const NAME: &str = "ranked.rr";
const MAGIC: &[u8; 8] = b"RRIDX001";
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
    blocks: Vec<Block<T>>,
}

pub(super) struct Snapshot {
    reader: BufReader<File>,
    blocks: Vec<Block<Term>>,
    documents: DocumentRegistry,
    pub fingerprints: Fingerprints,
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
    pub fn open(directory: &Path, expected: &Key) -> Result<Self> {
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
        let mut end = MAGIC.len() as u64;
        let mut previous = None;
        for block in &catalog.blocks {
            if block.end <= end || previous.is_some_and(|term| term >= &block.term) {
                return Err(CacheError::Invalid);
            }
            end = block.end;
            previous = Some(&block.term);
        }
        if end != start {
            return Err(CacheError::Invalid);
        }
        let mut fingerprints = Fingerprints::with_capacity(catalog.documents.len());
        let documents =
            DocumentRegistry::from_records(catalog.documents.into_iter().map(|(doc, hash)| {
                fingerprints.insert(doc.path.clone(), hash);
                doc
            }))
            .ok_or(CacheError::Invalid)?;
        Ok(Self {
            reader: BufReader::new(file),
            blocks: catalog.blocks,
            documents,
            fingerprints,
        })
    }

    /// A partial load is valid only when the scorer consults these exact lists.
    /// All document-level statistics are computed over the complete catalog.
    #[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.cache.read", skip_all, fields(available = self.blocks.len(), projected = selected.is_some())))]
    pub fn read(mut self, selected: Option<&HashSet<&Term>>) -> Result<InvertedIndex> {
        let mut buffer = Vec::new();
        let mut postings = HashMap::with_capacity(
            selected.map_or(self.blocks.len(), |set| set.len().min(self.blocks.len())),
        );
        let mut start = MAGIC.len() as u64;
        let mut read_position = None;
        for block in self.blocks {
            if selected.is_none_or(|terms| terms.contains(&block.term)) {
                if read_position != Some(start) {
                    self.reader.seek(SeekFrom::Start(start))?;
                }
                read_chunk(&mut self.reader, block.end - start, &mut buffer)?;
                if block.digest != digest(&buffer) {
                    return Err(CacheError::Invalid);
                }
                let list: OwnedPostingList = decode(&buffer)?;
                if list.is_empty() || list.keys().any(|id| self.documents.get(id).is_none()) {
                    return Err(CacheError::Invalid);
                }
                postings.insert(block.term, list);
                read_position = Some(block.end);
            }
            start = block.end;
        }
        #[cfg(feature = "tracing")]
        tracing::info!(blocks = postings.len(), "read term blocks");
        Ok(InvertedIndex::from_parts(postings, self.documents))
    }
}

#[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.cache.write", skip_all, fields(documents = index.num_docs(), terms = index.vocabulary_size())))]
pub(super) fn write(
    directory: &Path,
    key: Key,
    index: &InvertedIndex,
    fingerprints: &Fingerprints,
) -> Result<()> {
    let mut temporary = tempfile::NamedTempFile::new_in(directory)?;
    let mut file = BufWriter::with_capacity(64 * 1024, temporary.as_file_mut());
    file.write_all(MAGIC)?;
    let mut end = MAGIC.len() as u64;
    let mut entries = index.postings_iter().collect::<Vec<_>>();
    entries.sort_unstable_by_key(|&(term, _)| term);
    let mut blocks = Vec::with_capacity(entries.len());
    let mut buffer = Vec::new();
    for (term, list) in entries {
        buffer.clear();
        postcard::to_io(list, &mut buffer)?;
        file.write_all(&buffer)?;
        end = end
            .checked_add(buffer.len() as u64)
            .ok_or(CacheError::Invalid)?;
        blocks.push(Block {
            term,
            end,
            digest: digest(&buffer),
        });
    }
    let mut documents = Vec::with_capacity(index.num_docs());
    for doc in index.documents() {
        let hash = *fingerprints.get(&doc.path).ok_or(CacheError::Invalid)?;
        documents.push((doc, hash));
    }
    documents.sort_unstable_by_key(|(doc, _)| doc.id);
    buffer.clear();
    postcard::to_io(
        &Catalog {
            key,
            documents,
            blocks,
        },
        &mut buffer,
    )?;
    file.write_all(&buffer)?;
    file.write_all(&(buffer.len() as u64).to_le_bytes())?;
    file.write_all(blake3::hash(&buffer).as_bytes())?;
    file.flush()?;
    drop(file);
    temporary
        .persist(directory.join(NAME))
        .map_err(|e| e.error)?;
    Ok(())
}
