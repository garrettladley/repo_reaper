//! Encode independent blocks in parallel, then emit them in dictionary order.

use std::{
    io::{self, BufWriter, Write},
    path::Path,
};

use rayon::prelude::*;
use repo_reaper_index::InvertedIndex;
use repo_reaper_postings::OwnedPostingList;
use repo_reaper_types::Term;
use serde::Serialize;

use super::{Block, CacheError, Fingerprints, Key, MAGIC, NAME, Result, catalog::Catalog, digest};

type Entry<'a> = (&'a Term, &'a OwnedPostingList);

const BATCH: usize = 12;
const TERMS: usize = 128;
const BYTES: usize = 128 * 1024;

#[derive(Clone, Copy)]
struct Encoded {
    start: usize,
    end: usize,
    digest: [u8; 16],
}

struct Chunk {
    data: Box<[u8]>,
    blocks: Vec<Option<Encoded>>,
}

impl Chunk {
    fn new() -> Self {
        Self {
            data: vec![0; BYTES].into_boxed_slice(),
            blocks: Vec::with_capacity(TERMS),
        }
    }

    fn encode(&mut self, terms: &[Entry<'_>]) -> Result<()> {
        self.blocks.clear();
        let mut start = 0;
        for (_, list) in terms {
            match postcard::to_slice(list, &mut self.data[start..]) {
                Ok(bytes) => {
                    let end = start + bytes.len();
                    self.blocks.push(Some(Encoded {
                        start,
                        end,
                        digest: digest(bytes),
                    }));
                    start = end;
                }
                // Leave the partial write uncommitted. Later terms can use
                // the same space, and the writer handles this list alone.
                Err(postcard::Error::SerializeBufferFull) => self.blocks.push(None),
                Err(error) => return Err(error.into()),
            }
        }
        Ok(())
    }

    fn blocks(&self) -> impl Iterator<Item = Option<(&[u8], [u8; 16])>> {
        self.blocks
            .iter()
            .map(|b| b.map(|v| (&self.data[v.start..v.end], v.digest)))
    }
}

#[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.cache.blocks", skip_all, fields(terms = entries.len())))]
fn write_blocks<'a>(
    out: &mut impl Write,
    mut entries: Vec<Entry<'a>>,
) -> Result<Vec<Block<&'a Term>>> {
    entries.par_sort_unstable_by_key(|&(term, _)| term);
    let mut chunks = (0..BATCH.min(entries.len().div_ceil(TERMS)))
        .map(|_| Chunk::new())
        .collect::<Vec<_>>();
    let mut blocks = Vec::with_capacity(entries.len());
    let mut end = MAGIC.len() as u64;
    let mut overflow = Vec::new();
    for batch in entries.chunks(BATCH * TERMS) {
        let active = &mut chunks[..batch.len().div_ceil(TERMS)];
        active
            .par_iter_mut()
            .zip_eq(batch.par_chunks(TERMS))
            .try_for_each(|(chunk, terms)| chunk.encode(terms))?;
        let encoded = active.iter().flat_map(Chunk::blocks);
        for (&(term, list), block) in batch.iter().zip(encoded) {
            let (data, digest) = if let Some(block) = block {
                block
            } else {
                overflow.clear();
                postcard::to_io(list, &mut overflow)?;
                (overflow.as_slice(), digest(&overflow))
            };
            out.write_all(data)?;
            end = end
                .checked_add(data.len() as u64)
                .ok_or(CacheError::Invalid)?;
            blocks.push(Block { term, end, digest });
        }
    }
    Ok(blocks)
}

/// Hash only the prefix actually accepted by the underlying writer.
struct CheckedWriter<'a, W> {
    out: &'a mut W,
    hash: &'a mut blake3::Hasher,
}

impl<W: Write> Write for CheckedWriter<'_, W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let n = self.out.write(bytes)?;
        self.hash.update(&bytes[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }
}

#[cfg_attr(
    feature = "tracing",
    tracing::instrument(name = "rr.cache.catalog", skip_all)
)]
fn write_catalog(out: &mut impl Write, catalog: &impl Serialize) -> Result<()> {
    let mut hash = blake3::Hasher::new();
    let writer = CheckedWriter {
        out,
        hash: &mut hash,
    };
    postcard::to_io(catalog, BufWriter::with_capacity(64 * 1024, writer))?.flush()?;
    out.write_all(&hash.count().to_le_bytes())?;
    out.write_all(hash.finalize().as_bytes())?;
    Ok(())
}

#[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.cache.write", skip_all, fields(documents = index.num_docs(), terms = index.vocabulary_size())))]
pub(crate) fn write(
    directory: &Path,
    key: Key,
    index: &InvertedIndex,
    fingerprints: &Fingerprints,
) -> Result<()> {
    let mut temporary = tempfile::NamedTempFile::new_in(directory)?;
    let mut file = BufWriter::with_capacity(64 * 1024, temporary.as_file_mut());
    file.write_all(MAGIC)?;
    let blocks = write_blocks(&mut file, index.postings_iter().collect())?;
    let pages = super::dictionary::write(&mut file, &blocks)?;
    drop(blocks);
    let mut documents = Vec::with_capacity(index.num_docs());
    for doc in index.documents() {
        let hash = *fingerprints.get(&doc.path).ok_or(CacheError::Invalid)?;
        documents.push((doc, hash));
    }
    documents.sort_unstable_by_key(|(doc, _)| doc.id);
    write_catalog(
        &mut file,
        &Catalog {
            key,
            documents,
            pages,
        },
    )?;
    file.flush()?;
    drop(file);
    temporary
        .persist(directory.join(NAME))
        .map_err(|e| e.error)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use repo_reaper_postings::TermDocument;
    use repo_reaper_types::DocId;

    use super::*;

    #[test]
    fn empty_tail_and_oversized_blocks_match_serial_bytes_and_offsets() {
        let terms = (0..BATCH * TERMS + 3)
            .map(|i| Term(format!("key{i:05}")))
            .collect::<Vec<_>>();
        let make_list = |n: u32| {
            (0..n)
                .map(|i| {
                    (
                        DocId::from_u32(i),
                        TermDocument::unfielded(i as usize + 1, 1),
                    )
                })
                .collect::<OwnedPostingList>()
        };
        let small = make_list(1);
        let large = make_list(BYTES as u32 / 2);
        let list = |i: usize| {
            if i == 1 || i == BATCH * TERMS {
                &large
            } else {
                &small
            }
        };
        let entries = terms
            .iter()
            .enumerate()
            .map(|(i, term)| (term, list(i)))
            .rev()
            .collect();
        let mut file = MAGIC.to_vec();
        assert!(write_blocks(&mut file, vec![]).unwrap().is_empty());
        let blocks = write_blocks(&mut file, entries).unwrap();
        assert_eq!(blocks.len(), terms.len());
        let mut start = MAGIC.len();
        for (i, block) in blocks.iter().enumerate() {
            let expected = postcard::to_io(list(i), Vec::new()).unwrap();
            assert_eq!(block.term, &terms[i]);
            assert_eq!(block.digest, digest(&expected));
            assert_eq!(block.end as usize, start + expected.len());
            assert_eq!(&file[start..block.end as usize], expected);
            start = block.end as usize;
        }
        assert_eq!(file.len(), start);
    }

    #[test]
    fn short_writes_cover_exactly_the_serialized_catalog() {
        struct Partial(Vec<u8>);
        impl Write for Partial {
            fn write(&mut self, data: &[u8]) -> io::Result<usize> {
                self.0.write(&data[..data.len().min(19)])
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let values = (0..125_000u32).collect::<Vec<_>>();
        let expected = postcard::to_io(&values, Vec::new()).unwrap();
        let mut out = Partial(Vec::new());
        write_catalog(&mut out, &values).unwrap();
        let (data, tail) = out.0.split_at(expected.len());
        assert_eq!(data, expected);
        assert_eq!(&tail[..8], &(data.len() as u64).to_le_bytes());
        assert_eq!(&tail[8..], blake3::hash(data).as_bytes());
    }
}
