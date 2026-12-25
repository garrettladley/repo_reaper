use std::{
    collections::{BTreeSet, HashMap},
    fs::{self, File},
    hash::{Hash, Hasher},
    io::{self, BufWriter, Write},
    ops::Range,
    path::{Path, PathBuf},
};

use memmap2::{Mmap, MmapOptions};
use repo_reaper_types::DocId;

use super::{
    RegexCandidatePlan, RegexCandidateSelection, RegexPostingsError, Trigram,
    planner::{self, RegexPostingSource},
};

const LOOKUP_FILE_NAME: &str = "regex_lookup.bin";
const POSTINGS_FILE_NAME: &str = "regex_postings.bin";
const LOOKUP_MAGIC: &[u8; 8] = b"rrplu001";
const POSTINGS_MAGIC: &[u8; 8] = b"rrpst001";
const HEADER_LEN: usize = 16;
const LOOKUP_ENTRY_LEN: usize = 24;
const DOC_ID_LEN: usize = 4;

/// Read-only trigram postings backed by two memory-mapped files.
///
/// Only document IDs are stored, so the caller must keep the matching
/// `DocId` to path table. Trigrams are keyed by hash. A collision merges two
/// lists, which can add candidates but never lose one.
///
/// The files must not be modified while mapped. Writing again through this type
/// is safe, because it replaces the files and leaves open mappings alone.
///
/// ```
/// use repo_reaper_regex_search::{MmapRegexPostings, Trigram, TrigramIndex};
///
/// # let dir = tempfile::tempdir()?;
/// # let store = tempfile::tempdir()?;
/// std::fs::write(dir.path().join("a.txt"), "cat")?;
/// std::fs::write(dir.path().join("b.txt"), "dog")?;
/// let index = TrigramIndex::new(dir.path());
/// index.write_mmap_postings(store.path())?;
///
/// let cat = Trigram(['c', 'a', 't']);
/// let postings = MmapRegexPostings::open(store.path())?;
/// assert_eq!(postings.postings(&cat)?.unwrap().len(), 1);
/// assert_eq!(postings.postings(&cat)?, index.postings(&cat));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct MmapRegexPostings {
    lookup: Mmap,
    postings: Mmap,
}

impl MmapRegexPostings {
    /// Writes `postings` into `directory`, creating it if needed.
    ///
    /// Replaces `regex_lookup.bin` and `regex_postings.bin` one after the other.
    /// Each replacement is atomic but the pair is not, so do not open the directory
    /// while a write is in progress.
    ///
    /// ```
    /// use std::collections::HashMap;
    /// use repo_reaper_regex_search::{MmapRegexPostings, Trigram};
    /// use repo_reaper_types::DocId;
    ///
    /// # let store = tempfile::tempdir()?;
    /// let cat = Trigram(['c', 'a', 't']);
    /// let ids = [DocId::from_u32(3), DocId::from_u32(9)].into();
    /// MmapRegexPostings::write(store.path(), &HashMap::from([(cat, ids)]))?;
    ///
    /// let found = MmapRegexPostings::open(store.path())?.postings(&cat)?.unwrap();
    /// assert_eq!(found, [DocId::from_u32(3), DocId::from_u32(9)].into());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn write(
        directory: impl AsRef<Path>,
        postings: &HashMap<Trigram, BTreeSet<DocId>>,
    ) -> Result<(), RegexPostingsError> {
        Self::write_lists(
            directory.as_ref(),
            postings
                .iter()
                .map(|(gram, rows)| (gram, rows.iter().map(|id| id.as_u32()))),
        )
    }

    pub(crate) fn write_masked(
        directory: impl AsRef<Path>,
        postings: &super::candidate_mask::Postings,
    ) -> Result<(), RegexPostingsError> {
        Self::write_lists(
            directory.as_ref(),
            postings
                .iter()
                .map(|(gram, rows)| (gram, rows.iter().map(|&(id, _)| id))),
        )
    }

    fn write_lists<'a, L: ExactSizeIterator<Item = u32>>(
        directory: &Path,
        postings: impl Iterator<Item = (&'a Trigram, L)>,
    ) -> Result<(), RegexPostingsError> {
        fs::create_dir_all(directory)?;
        let mut entries = postings
            .map(|(gram, ids)| LookupEntry {
                hash: trigram_hash(gram),
                gram: *gram,
                ids,
            })
            .collect::<Vec<_>>();
        entries.sort_unstable_by_key(|item| (item.hash, item.gram));
        // Never truncate the backing file of a live mapping.
        let mut lists = tempfile::NamedTempFile::new_in(directory)?;
        let mut keys = tempfile::NamedTempFile::new_in(directory)?;
        {
            let mut data = BufWriter::new(lists.as_file_mut());
            let mut lookup = BufWriter::new(keys.as_file_mut());
            data.write_all(POSTINGS_MAGIC)?;
            write_u64(&mut data, entries.len() as u64)?;
            lookup.write_all(LOOKUP_MAGIC)?;
            write_u64(&mut lookup, entries.len() as u64)?;
            let mut offset = HEADER_LEN as u64;
            for entry in entries {
                let count = entry.ids.len() as u64;
                write_u64(&mut lookup, entry.hash)?;
                write_u64(&mut lookup, offset)?;
                write_u64(&mut lookup, count)?;
                for id in entry.ids {
                    write_u32(&mut data, id)?;
                }
                offset += count * DOC_ID_LEN as u64;
            }
            data.flush()?;
            lookup.flush()?;
        }
        lists
            .persist(directory.join(POSTINGS_FILE_NAME))
            .map_err(|e| e.error)?;
        keys.persist(directory.join(LOOKUP_FILE_NAME))
            .map_err(|e| e.error)?;
        Ok(())
    }

    /// Maps the postings that [`write`](Self::write) left in `directory`.
    ///
    /// Checks both headers and the length of the lookup file. Damaged posting lists
    /// are only noticed when a lookup reads them.
    ///
    /// ```
    /// use repo_reaper_regex_search::{MmapRegexPostings, TrigramIndex};
    ///
    /// # let dir = tempfile::tempdir()?;
    /// # let store = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("a.txt"), "cats")?;
    /// TrigramIndex::new(dir.path()).write_mmap_postings(store.path())?;
    ///
    /// let postings = MmapRegexPostings::open(store.path())?;
    /// assert_eq!(postings.lookup_entry_count()?, 2); // "cat" and "ats"
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn open(directory: impl AsRef<Path>) -> Result<Self, RegexPostingsError> {
        let lookup = mmap_read_only(directory.as_ref().join(LOOKUP_FILE_NAME))?;
        let postings = mmap_read_only(directory.as_ref().join(POSTINGS_FILE_NAME))?;
        validate_header(&lookup, LOOKUP_MAGIC)?;
        validate_header(&postings, POSTINGS_MAGIC)?;
        validate_lookup_len(&lookup)?;

        Ok(Self { lookup, postings })
    }

    /// Returns the documents containing `trigram`, or `None` if it was not indexed.
    ///
    /// A hash collision can add documents that do not contain it. Takes a binary
    /// search over the lookup file and reads one posting list.
    ///
    /// ```
    /// use std::collections::HashMap;
    /// use repo_reaper_regex_search::{MmapRegexPostings, Trigram};
    /// use repo_reaper_types::DocId;
    ///
    /// # let store = tempfile::tempdir()?;
    /// let cat = Trigram(['c', 'a', 't']);
    /// let ids = [DocId::from_u32(3), DocId::from_u32(9)].into();
    /// MmapRegexPostings::write(store.path(), &HashMap::from([(cat, ids)]))?;
    /// let postings = MmapRegexPostings::open(store.path())?;
    ///
    /// assert!(postings.postings(&cat)?.unwrap().contains(&DocId::from_u32(9)));
    /// assert_eq!(postings.postings(&Trigram(['d', 'o', 'g']))?, None);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn postings(
        &self,
        trigram: &Trigram,
    ) -> Result<Option<BTreeSet<DocId>>, RegexPostingsError> {
        let hash = trigram_hash(trigram);
        let mut candidates = BTreeSet::new();
        let entry_range = self.lookup_entry_range(hash)?;
        let mut matched = false;

        for index in entry_range {
            let entry = self.lookup_entry(index)?;
            matched = true;
            candidates.extend(self.read_posting_list(entry.offset, entry.doc_count)?);
        }

        Ok(matched.then_some(candidates))
    }

    /// Selects the documents that may satisfy `plan`, reading only the posting lists
    /// the planner needs.
    ///
    /// `all_doc_ids` lists every live document. The planner returns all of it when
    /// the plan cannot narrow the search, and uses its length to judge whether a
    /// posting list is worth reading.
    ///
    /// ```
    /// use repo_reaper_regex_search::{MmapRegexPostings, TrigramIndex, plan_pattern};
    ///
    /// # let dir = tempfile::tempdir()?;
    /// # let store = tempfile::tempdir()?;
    /// let mut ids = Vec::new();
    /// for (name, text) in [("a", "cat"), ("b", "dog"), ("c", "cow")] {
    ///     std::fs::write(dir.path().join(name), text)?;
    /// }
    /// let index = TrigramIndex::new(dir.path());
    /// for name in ["a", "b", "c"] {
    ///     ids.extend(index.doc_id(&dir.path().join(name)));
    /// }
    /// index.write_mmap_postings(store.path())?;
    ///
    /// let postings = MmapRegexPostings::open(store.path())?;
    /// let found = postings.planned_candidates_for_regex_plan(&plan_pattern("cat|dog"), &ids)?;
    /// assert_eq!(found.candidates, [ids[0], ids[1]].into());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn planned_candidates_for_regex_plan(
        &self,
        plan: &RegexCandidatePlan,
        all_doc_ids: &[DocId],
    ) -> Result<RegexCandidateSelection, RegexPostingsError> {
        planner::try_plan_candidates(plan, self, all_doc_ids)
    }

    /// Returns the number of trigrams stored. Colliding trigrams count separately.
    ///
    /// ```
    /// use std::collections::HashMap;
    /// use repo_reaper_regex_search::{MmapRegexPostings, Trigram};
    /// use repo_reaper_types::DocId;
    ///
    /// # let store = tempfile::tempdir()?;
    /// let cat = Trigram(['c', 'a', 't']);
    /// let ids = [DocId::from_u32(3), DocId::from_u32(9)].into();
    /// MmapRegexPostings::write(store.path(), &HashMap::from([(cat, ids)]))?;
    /// assert_eq!(MmapRegexPostings::open(store.path())?.lookup_entry_count()?, 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn lookup_entry_count(&self) -> Result<usize, RegexPostingsError> {
        read_count(&self.lookup)
    }

    /// Returns the combined size of both files in bytes.
    ///
    /// This is address space, not resident memory. Each file has a 16-byte header.
    /// A trigram costs 24 bytes and each document in its list costs 4.
    ///
    /// ```
    /// use std::collections::HashMap;
    /// use repo_reaper_regex_search::{MmapRegexPostings, Trigram};
    /// use repo_reaper_types::DocId;
    ///
    /// # let store = tempfile::tempdir()?;
    /// let cat = Trigram(['c', 'a', 't']);
    /// let ids = [DocId::from_u32(3), DocId::from_u32(9)].into();
    /// MmapRegexPostings::write(store.path(), &HashMap::from([(cat, ids)]))?;
    /// let postings = MmapRegexPostings::open(store.path())?;
    /// assert_eq!(postings.mapped_bytes(), (16 + 24) + (16 + 2 * 4));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn mapped_bytes(&self) -> usize {
        self.lookup.len() + self.postings.len()
    }

    fn lookup_entry(&self, index: usize) -> Result<StoredLookupEntry, RegexPostingsError> {
        let start = HEADER_LEN + index * LOOKUP_ENTRY_LEN;
        let end = start + LOOKUP_ENTRY_LEN;
        let bytes = self
            .lookup
            .get(start..end)
            .ok_or(RegexPostingsError::InvalidFormat)?;

        Ok(StoredLookupEntry {
            hash: read_u64(&bytes[0..8])?,
            offset: read_u64(&bytes[8..16])?,
            doc_count: read_u64(&bytes[16..24])?,
        })
    }

    fn posting_len_for_hash(&self, hash: u64) -> Result<Option<usize>, RegexPostingsError> {
        let mut posting_len = 0usize;
        let entry_range = self.lookup_entry_range(hash)?;
        let mut matched = false;

        for index in entry_range {
            let entry = self.lookup_entry(index)?;
            matched = true;
            posting_len = posting_len
                .checked_add(
                    usize::try_from(entry.doc_count)
                        .map_err(|_| RegexPostingsError::FileTooLarge)?,
                )
                .ok_or(RegexPostingsError::FileTooLarge)?;
        }

        Ok(matched.then_some(posting_len))
    }

    fn lookup_entry_range(&self, hash: u64) -> Result<Range<usize>, RegexPostingsError> {
        let entry_count = read_count(&self.lookup)?;
        let lower = self.partition_point(entry_count, |entry_hash| entry_hash < hash)?;
        let upper = self.partition_point(entry_count, |entry_hash| entry_hash <= hash)?;
        Ok(lower..upper)
    }

    fn partition_point(
        &self,
        entry_count: usize,
        predicate: impl Fn(u64) -> bool,
    ) -> Result<usize, RegexPostingsError> {
        let mut left = 0;
        let mut right = entry_count;

        while left < right {
            let mid = left + (right - left) / 2;
            let entry = self.lookup_entry(mid)?;
            if predicate(entry.hash) {
                left = mid + 1;
            } else {
                right = mid;
            }
        }

        Ok(left)
    }

    fn read_posting_list(
        &self,
        offset: u64,
        doc_count: u64,
    ) -> Result<BTreeSet<DocId>, RegexPostingsError> {
        let start = usize::try_from(offset).map_err(|_| RegexPostingsError::FileTooLarge)?;
        let byte_len = usize::try_from(doc_count)
            .map_err(|_| RegexPostingsError::FileTooLarge)?
            .checked_mul(DOC_ID_LEN)
            .ok_or(RegexPostingsError::FileTooLarge)?;
        let end = start
            .checked_add(byte_len)
            .ok_or(RegexPostingsError::FileTooLarge)?;
        let bytes = self
            .postings
            .get(start..end)
            .ok_or(RegexPostingsError::InvalidFormat)?;

        bytes
            .as_chunks::<DOC_ID_LEN>()
            .0
            .iter()
            .map(|chunk| read_u32(chunk).map(DocId::from_u32))
            .collect()
    }
}

impl RegexPostingSource for MmapRegexPostings {
    type Error = RegexPostingsError;

    fn posting_len(&self, trigram: &Trigram) -> Result<Option<usize>, Self::Error> {
        self.posting_len_for_hash(trigram_hash(trigram))
    }

    fn postings(&self, trigram: &Trigram) -> Result<Option<Vec<u32>>, Self::Error> {
        let doc_ids = Self::postings(self, trigram)?;
        Ok(doc_ids.map(|doc_ids| doc_ids.iter().map(|doc_id| doc_id.as_u32()).collect()))
    }
}

#[derive(Debug)]
struct LookupEntry<L> {
    hash: u64,
    gram: Trigram,
    ids: L,
}

#[derive(Debug)]
struct StoredLookupEntry {
    hash: u64,
    offset: u64,
    doc_count: u64,
}

fn mmap_read_only(path: PathBuf) -> Result<Mmap, RegexPostingsError> {
    let file = File::open(path)?;
    // SAFETY: Repo Reaper writes immutable index files and opens them read-only here.
    // Callers must replace an index by writing new files instead of mutating mapped bytes.
    let mmap = unsafe { MmapOptions::new().map(&file)? };
    Ok(mmap)
}

fn validate_header(bytes: &[u8], magic: &[u8; 8]) -> Result<(), RegexPostingsError> {
    if bytes.len() < HEADER_LEN || &bytes[..8] != magic {
        return Err(RegexPostingsError::InvalidFormat);
    }
    Ok(())
}

fn validate_lookup_len(bytes: &[u8]) -> Result<(), RegexPostingsError> {
    let entry_count = read_count(bytes)?;
    let entries_len = entry_count
        .checked_mul(LOOKUP_ENTRY_LEN)
        .ok_or(RegexPostingsError::FileTooLarge)?;
    let expected_len = HEADER_LEN
        .checked_add(entries_len)
        .ok_or(RegexPostingsError::FileTooLarge)?;

    if bytes.len() != expected_len {
        return Err(RegexPostingsError::InvalidFormat);
    }

    Ok(())
}

fn read_count(bytes: &[u8]) -> Result<usize, RegexPostingsError> {
    usize::try_from(read_u64(&bytes[8..16])?).map_err(|_| RegexPostingsError::FileTooLarge)
}

fn trigram_hash(trigram: &Trigram) -> u64 {
    let mut hasher = StableHasher::default();
    trigram.0.iter().collect::<String>().hash(&mut hasher);
    hasher.finish()
}

#[derive(Default)]
struct StableHasher(u64);

impl Hasher for StableHasher {
    fn write(&mut self, bytes: &[u8]) {
        const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
        if self.0 == 0 {
            self.0 = 0xcbf2_9ce4_8422_2325;
        }
        for byte in bytes {
            self.0 ^= u64::from(*byte);
            self.0 = self.0.wrapping_mul(FNV_PRIME);
        }
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

fn write_u32(writer: &mut impl Write, value: u32) -> io::Result<()> {
    writer.write_all(&value.to_le_bytes())
}

fn write_u64(writer: &mut impl Write, value: u64) -> io::Result<()> {
    writer.write_all(&value.to_le_bytes())
}

fn read_u32(bytes: &[u8]) -> Result<u32, RegexPostingsError> {
    let bytes: [u8; 4] = bytes
        .try_into()
        .map_err(|_| RegexPostingsError::InvalidFormat)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64(bytes: &[u8]) -> Result<u64, RegexPostingsError> {
    let bytes: [u8; 8] = bytes
        .try_into()
        .map_err(|_| RegexPostingsError::InvalidFormat)?;
    Ok(u64::from_le_bytes(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_collisions_union_posting_lists_as_broader_candidates() {
        let temp = tempfile::tempdir().unwrap();
        let hash = trigram_hash(&Trigram(['a', 'b', 'c']));
        let lookup_path = temp.path().join(LOOKUP_FILE_NAME);
        let postings_path = temp.path().join(POSTINGS_FILE_NAME);

        let mut postings_file = File::create(postings_path).unwrap();
        postings_file.write_all(POSTINGS_MAGIC).unwrap();
        write_u64(&mut postings_file, 2).unwrap();
        write_u32(&mut postings_file, 1).unwrap();
        write_u32(&mut postings_file, 2).unwrap();
        write_u32(&mut postings_file, 3).unwrap();

        let mut lookup_file = File::create(lookup_path).unwrap();
        lookup_file.write_all(LOOKUP_MAGIC).unwrap();
        write_u64(&mut lookup_file, 2).unwrap();
        write_u64(&mut lookup_file, hash).unwrap();
        write_u64(&mut lookup_file, HEADER_LEN as u64).unwrap();
        write_u64(&mut lookup_file, 2).unwrap();
        write_u64(&mut lookup_file, hash).unwrap();
        write_u64(&mut lookup_file, (HEADER_LEN + 2 * DOC_ID_LEN) as u64).unwrap();
        write_u64(&mut lookup_file, 1).unwrap();
        drop(lookup_file);
        drop(postings_file);

        let postings = MmapRegexPostings::open(temp.path()).unwrap();
        let doc_ids = postings
            .postings(&Trigram(['a', 'b', 'c']))
            .unwrap()
            .unwrap();

        assert_eq!(
            doc_ids,
            [DocId::from_u32(1), DocId::from_u32(2), DocId::from_u32(3)]
                .into_iter()
                .collect()
        );
    }
}
