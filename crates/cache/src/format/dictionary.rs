//! Group sorted term records behind an upper bound and a checksum. A hit
//! needs one dictionary page before the posting list can be read.

use std::io::{Read, Seek, SeekFrom, Write};

use repo_reaper_types::Term;
use serde::{Deserialize, Serialize};

use super::{Block, CacheError, MAGIC, Result, decode, digest, read_chunk};

const PAGE: usize = 128;
const FIRST: u64 = MAGIC.len() as u64;

#[derive(Serialize, Deserialize)]
pub(super) struct Page<T> {
    last: T,
    postings_end: u64,
    end: u64,
    digest: [u8; 16],
}

pub(super) fn write<'a>(
    out: &mut impl Write,
    blocks: &[Block<&'a Term>],
) -> Result<Vec<Page<&'a Term>>> {
    let mut end = blocks.last().map_or(FIRST, |b| b.end);
    let mut pages = Vec::with_capacity(blocks.len().div_ceil(PAGE));
    let mut data = Vec::new();
    for group in blocks.chunks(PAGE) {
        let last = group.last().expect("nonempty chunk");
        data.clear();
        data = postcard::to_extend(group, data)?;
        out.write_all(&data)?;
        end = end
            .checked_add(data.len() as u64)
            .ok_or(CacheError::Invalid)?;
        pages.push(Page {
            last: last.term,
            postings_end: last.end,
            end,
            digest: digest(&data),
        });
    }
    Ok(pages)
}

pub(super) struct Dictionary {
    pages: Vec<Page<Term>>,
    loaded: Vec<Option<Vec<Block<Term>>>>,
}

impl Dictionary {
    pub fn new(pages: Vec<Page<Term>>, catalog_start: u64) -> Result<Self> {
        let mut previous = None;
        let mut postings_end = FIRST;
        let mut end = pages.last().map_or(FIRST, |p| p.postings_end);
        for page in &pages {
            if page.end <= end
                || page.postings_end <= postings_end
                || previous.is_some_and(|key| key >= &page.last)
            {
                return Err(CacheError::Invalid);
            }
            previous = Some(&page.last);
            postings_end = page.postings_end;
            end = page.end;
        }
        if end != catalog_start {
            return Err(CacheError::Invalid);
        }
        let loaded = (0..pages.len()).map(|_| None).collect();
        Ok(Self { pages, loaded })
    }

    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    pub fn capacity(&self) -> usize {
        self.pages.len() * PAGE
    }

    fn first_posting(&self, n: usize) -> u64 {
        if n == 0 {
            FIRST
        } else {
            self.pages[n - 1].postings_end
        }
    }

    pub fn read(
        &self,
        n: usize,
        reader: &mut (impl Read + Seek),
        buffer: &mut Vec<u8>,
    ) -> Result<Vec<Block<Term>>> {
        let page = &self.pages[n];
        let start = if n == 0 {
            self.pages.last().expect("page exists").postings_end
        } else {
            self.pages[n - 1].end
        };
        reader.seek(SeekFrom::Start(start))?;
        read_chunk(reader, page.end - start, buffer)?;
        if digest(buffer) != page.digest {
            return Err(CacheError::Invalid);
        }
        let blocks: Vec<Block<Term>> = decode(buffer)?;
        if blocks.is_empty()
            || blocks.len() > PAGE
            || (n + 1 < self.pages.len() && blocks.len() != PAGE)
        {
            return Err(CacheError::Invalid);
        }
        let mut end = self.first_posting(n);
        let mut previous = n.checked_sub(1).map(|i| &self.pages[i].last);
        for block in &blocks {
            if block.end <= end || previous.is_some_and(|term| term >= &block.term) {
                return Err(CacheError::Invalid);
            }
            end = block.end;
            previous = Some(&block.term);
        }
        if end != page.postings_end || previous != Some(&page.last) {
            return Err(CacheError::Invalid);
        }
        Ok(blocks)
    }

    pub fn lookup(
        &mut self,
        term: &Term,
        reader: &mut (impl Read + Seek),
        buffer: &mut Vec<u8>,
    ) -> Result<Option<(u64, &Block<Term>)>> {
        let n = self.pages.partition_point(|page| page.last < *term);
        if n == self.pages.len() {
            return Ok(None);
        }
        if self.loaded[n].is_none() {
            self.loaded[n] = Some(self.read(n, reader, buffer)?);
        }
        let blocks = self.loaded[n].as_ref().expect("loaded above");
        let Ok(i) = blocks.binary_search_by(|b| b.term.cmp(term)) else {
            return Ok(None);
        };
        let start = if i == 0 {
            self.first_posting(n)
        } else {
            blocks[i - 1].end
        };
        Ok(Some((start, &blocks[i])))
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn fixture(n: usize) -> (Vec<u8>, Vec<Page<Term>>) {
        let terms = (0..n)
            .map(|i| Term(format!("key{:05}", 2 * i)))
            .collect::<Vec<_>>();
        let mut file = MAGIC.to_vec();
        let blocks = terms
            .iter()
            .enumerate()
            .map(|(i, term)| {
                let bytes = [i as u8; 3];
                file.extend(bytes);
                Block {
                    term,
                    end: file.len() as u64,
                    digest: digest(&bytes),
                }
            })
            .collect::<Vec<_>>();
        let pages = write(&mut file, &blocks).unwrap();
        let pages = decode(&postcard::to_stdvec(&pages).unwrap()).unwrap();
        (file, pages)
    }

    #[test]
    fn every_hit_and_miss_matches_a_flat_dictionary() {
        for n in [0, 1, PAGE - 1, PAGE, PAGE + 1, 2 * PAGE, 2 * PAGE + 1] {
            let (data, pages) = fixture(n);
            let mut dict = Dictionary::new(pages, data.len() as u64).unwrap();
            let mut reader = Cursor::new(&data);
            let mut buf = Vec::new();
            for i in (0..=2 * n + 1).rev().chain(0..=2 * n + 1) {
                let key = Term(format!("key{i:05}"));
                let found = dict.lookup(&key, &mut reader, &mut buf).unwrap();
                if i % 2 == 1 || i / 2 >= n {
                    assert!(found.is_none());
                } else {
                    let (start, block) = found.unwrap();
                    assert_eq!(block.term, key);
                    assert_eq!(start as usize, MAGIC.len() + 3 * (i / 2));
                    assert_eq!(block.end, start + 3);
                    assert_eq!(block.digest, digest(&[(i / 2) as u8; 3]));
                }
            }
            assert!(
                dict.lookup(&Term(String::new()), &mut reader, &mut buf)
                    .unwrap()
                    .is_none()
            );
        }
    }

    #[test]
    fn a_damaged_page_only_fails_when_the_query_needs_it() {
        let (mut data, pages) = fixture(2 * PAGE);
        let second = pages[0].end as usize;
        data[second] ^= 1;
        let mut dict = Dictionary::new(pages, data.len() as u64).unwrap();
        let mut reader = Cursor::new(data);
        let mut buf = Vec::new();
        let first = Term("key00000".to_owned());
        assert!(
            dict.lookup(&first, &mut reader, &mut buf)
                .unwrap()
                .is_some()
        );
        assert!(dict.loaded[1].is_none());
        let offset = reader.position();
        assert!(
            dict.lookup(&first, &mut reader, &mut buf)
                .unwrap()
                .is_some()
        );
        assert_eq!(reader.position(), offset);
        assert!(
            dict.lookup(&Term(format!("key{:05}", 2 * PAGE)), &mut reader, &mut buf)
                .is_err()
        );
        assert!(dict.loaded[1].is_none());
    }

    #[test]
    fn reject_inconsistent_directory_and_cross_page_bounds() {
        fn invalid(edit: impl FnOnce(&mut [Page<Term>])) {
            let (data, mut pages) = fixture(PAGE + 2);
            edit(&mut pages);
            if let Ok(dict) = Dictionary::new(pages, data.len() as u64) {
                let mut reader = Cursor::new(data);
                assert!(
                    (0..dict.page_count()).any(|n| dict.read(n, &mut reader, &mut vec![]).is_err())
                );
            }
        }
        invalid(|p| p[0].last = p[1].last.clone());
        invalid(|p| p[0].last = Term("a".to_owned()));
        invalid(|p| p[0].postings_end -= 1);
        invalid(|p| p[1].postings_end = p[0].postings_end);
        invalid(|p| p[1].end = p[0].end);
        invalid(|p| p[0].end += 1);
        invalid(|p| p[1].end += 1);
    }

    #[test]
    fn a_valid_checksum_cannot_hide_bad_records() {
        fn invalid(edit: impl FnOnce(&mut Vec<Block<Term>>)) {
            let (mut data, mut pages) = fixture(3);
            let start = pages[0].postings_end as usize;
            let mut blocks = decode(&data[start..]).unwrap();
            edit(&mut blocks);
            data.truncate(start);
            postcard::to_io(&blocks, &mut data).unwrap();
            pages[0].end = data.len() as u64;
            pages[0].digest = digest(&data[start..]);
            let dict = Dictionary::new(pages, data.len() as u64).unwrap();
            assert!(dict.read(0, &mut Cursor::new(data), &mut vec![]).is_err());
        }
        invalid(Vec::clear);
        invalid(|blocks| blocks[0].term = blocks[1].term.clone());
        invalid(|blocks| blocks[1].term = Term("z".to_owned()));
        invalid(|blocks| blocks[2].term = Term("z".to_owned()));
        invalid(|blocks| blocks[0].end = FIRST);
        invalid(|blocks| blocks[1].end = blocks[0].end);
        invalid(|blocks| blocks[2].end += 1);
    }
}
