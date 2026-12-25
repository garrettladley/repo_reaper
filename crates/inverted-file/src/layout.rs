use std::{
    collections::{BTreeMap, HashMap},
    fs, io,
    path::{Path, PathBuf},
};

use repo_reaper_index::InvertedIndex;
use repo_reaper_postings::TermDocument;
use repo_reaper_types::{DocId, Term};

use crate::{
    compression::{CompressedPostingList, append_frequencies, decode_postings},
    skips::SkipTable,
};

const LEXICON_FILE: &str = "lexicon.json";
const POSTINGS_FILE: &str = "postings.bin";

/// Locates one term's postings in `postings.bin` and records its frequencies.
///
/// ```
/// # use std::collections::HashMap;
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_types::Term;
/// # fn word_counts(text: &str) -> HashMap<Term, u32> {
/// #     let mut counts = HashMap::new();
/// #     for word in text.split_whitespace() {
/// #         *counts.entry(Term(word.to_string())).or_default() += 1;
/// #     }
/// #     counts
/// # }
/// use repo_reaper_inverted_file::InvertedFileLayout;
///
/// let source = tempfile::tempdir()?;
/// std::fs::write(source.path().join("a.rs"), "rust rust search")?;
/// std::fs::write(source.path().join("b.rs"), "rust")?;
/// let index = InvertedIndex::new(source.path(), word_counts, Some(source.path()));
///
/// let export = tempfile::tempdir()?;
/// let entries = InvertedFileLayout::write(&index, export.path())?;
///
/// let rust = &entries[0];
/// assert_eq!(rust.term, "rust");
/// assert_eq!((rust.document_frequency, rust.collection_frequency), (2, 3));
/// // Two documents at three bytes each, at the start of the file.
/// assert_eq!((rust.offset, rust.byte_len), (0, 6));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LexiconEntry {
    /// The indexed term, exactly as the index stores it.
    pub term: String,
    /// Byte offset of the first posting in `postings.bin`.
    pub offset: u64,
    /// Length of the encoded postings in bytes.
    pub byte_len: u64,
    /// Number of documents that contain the term.
    pub document_frequency: usize,
    /// Total occurrences of the term across all documents.
    pub collection_frequency: usize,
}

/// A frequency-only copy of an index, stored in two files.
///
/// `lexicon.json` holds the [`LexiconEntry`] list and `postings.bin` holds the
/// encoded postings of every term, one after another. Paths, document lengths,
/// fields and positions are not exported.
///
/// An open layout keeps both files in memory and decodes postings per lookup.
///
/// ```
/// # use std::collections::HashMap;
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_types::Term;
/// # fn word_counts(text: &str) -> HashMap<Term, u32> {
/// #     let mut counts = HashMap::new();
/// #     for word in text.split_whitespace() {
/// #         *counts.entry(Term(word.to_string())).or_default() += 1;
/// #     }
/// #     counts
/// # }
/// use repo_reaper_inverted_file::InvertedFileLayout;
/// use std::path::Path;
///
/// let source = tempfile::tempdir()?;
/// std::fs::write(source.path().join("a.rs"), "rust rust search")?;
/// std::fs::write(source.path().join("b.rs"), "rust")?;
/// let index = InvertedIndex::new(source.path(), word_counts, Some(source.path()));
///
/// let export = tempfile::tempdir()?;
/// InvertedFileLayout::write(&index, export.path())?;
/// let layout = InvertedFileLayout::open(export.path())?;
///
/// let postings = layout.postings_for("rust")?.unwrap();
/// let a = index.doc_id(Path::new("a.rs")).unwrap();
/// assert_eq!(postings.len(), 2);
/// assert_eq!(postings[&a].term_freq(), 2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct InvertedFileLayout {
    lexicon: BTreeMap<String, LexiconEntry>,
    postings: Vec<u8>,
}

/// Why an export could not be written, opened or read.
///
/// ```
/// use repo_reaper_inverted_file::{InvertedFileError, InvertedFileLayout};
///
/// let empty = tempfile::tempdir()?;
/// let error = InvertedFileLayout::open(empty.path()).unwrap_err();
/// let InvertedFileError::Io { path, source } = error else {
///     panic!("expected an io error");
/// };
/// assert_eq!(path, empty.path().join("lexicon.json"));
/// assert_eq!(source.kind(), std::io::ErrorKind::NotFound);
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Debug, thiserror::Error)]
pub enum InvertedFileError {
    /// The export directory or one of its files could not be created, written or read.
    #[error("inverted file io failed for {path}: {source}")]
    Io {
        /// File or directory that failed.
        path: PathBuf,
        #[source]
        /// Error from the operating system.
        source: io::Error,
    },
    /// The lexicon could not be converted to or from JSON.
    #[error("lexicon json failed for {path}: {source}")]
    Json {
        /// The `lexicon.json` file involved.
        path: PathBuf,
        #[source]
        /// Error from the JSON library.
        source: serde_json::Error,
    },
    /// A term's postings could not be encoded or decoded, or a skip block size was zero.
    #[error("compressed posting list for {term} is invalid: {source}")]
    Compression {
        /// Term whose postings failed.
        term: String,
        #[source]
        /// What was wrong with the postings.
        source: crate::compression::CompressionError,
    },
}

impl InvertedFileLayout {
    /// Exports the term frequencies of `index` into `index_dir`.
    ///
    /// Creates the directory if needed and replaces an existing export. Returns
    /// the entries written to the lexicon, sorted by term.
    ///
    /// The two files are written one after the other, not atomically. A failure
    /// between them can leave new postings next to an old lexicon.
    ///
    /// # Errors
    ///
    /// Returns [`InvertedFileError::Io`] if the directory or a file cannot be
    /// written, and [`InvertedFileError::Compression`] if a frequency exceeds
    /// `u32::MAX`.
    ///
    /// ```
    /// # use std::collections::HashMap;
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_types::Term;
    /// # fn word_counts(text: &str) -> HashMap<Term, u32> {
    /// #     let mut counts = HashMap::new();
    /// #     for word in text.split_whitespace() {
    /// #         *counts.entry(Term(word.to_string())).or_default() += 1;
    /// #     }
    /// #     counts
    /// # }
    /// use repo_reaper_inverted_file::InvertedFileLayout;
    ///
    /// let source = tempfile::tempdir()?;
    /// std::fs::write(source.path().join("a.rs"), "rust rust search")?;
    /// std::fs::write(source.path().join("b.rs"), "rust")?;
    /// let index = InvertedIndex::new(source.path(), word_counts, Some(source.path()));
    ///
    /// let export = tempfile::tempdir()?;
    /// let entries = InvertedFileLayout::write(&index, export.path())?;
    ///
    /// let terms: Vec<_> = entries.iter().map(|entry| entry.term.as_str()).collect();
    /// assert_eq!(terms, ["rust", "search"]);
    /// let postings = std::fs::metadata(export.path().join("postings.bin"))?;
    /// assert_eq!(postings.len(), entries[1].offset + entries[1].byte_len);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn write(
        index: &InvertedIndex,
        index_dir: &Path,
    ) -> Result<Vec<LexiconEntry>, InvertedFileError> {
        fs::create_dir_all(index_dir).map_err(|source| InvertedFileError::Io {
            path: index_dir.to_path_buf(),
            source,
        })?;

        let mut postings_bytes = Vec::new();
        let mut lexicon = Vec::with_capacity(index.vocabulary_size());
        let mut terms = index.postings_iter().collect::<Vec<_>>();
        terms.sort_unstable_by_key(|(term, _)| *term);

        for (term, documents) in terms {
            let offset = postings_bytes.len();
            let collection_frequency =
                append_frequencies(documents, &mut postings_bytes).map_err(|source| {
                    InvertedFileError::Compression {
                        term: term.0.clone(),
                        source,
                    }
                })?;
            lexicon.push(LexiconEntry {
                term: term.0.clone(),
                offset: offset as u64,
                byte_len: (postings_bytes.len() - offset) as u64,
                document_frequency: documents.len(),
                collection_frequency,
            });
        }

        let postings_path = index_dir.join(POSTINGS_FILE);
        fs::write(&postings_path, &postings_bytes).map_err(|source| InvertedFileError::Io {
            path: postings_path,
            source,
        })?;

        let lexicon_path = index_dir.join(LEXICON_FILE);
        let json =
            serde_json::to_vec_pretty(&lexicon).map_err(|source| InvertedFileError::Json {
                path: lexicon_path.clone(),
                source,
            })?;
        fs::write(&lexicon_path, json).map_err(|source| InvertedFileError::Io {
            path: lexicon_path,
            source,
        })?;

        Ok(lexicon)
    }

    /// Reads an export written by [`write`](Self::write) into memory.
    ///
    /// Postings are not checked here. Damaged ones are reported by
    /// [`postings_for`](Self::postings_for) and
    /// [`skip_table_for`](Self::skip_table_for).
    ///
    /// # Errors
    ///
    /// Returns [`InvertedFileError::Io`] if either file cannot be read, and
    /// [`InvertedFileError::Json`] if the lexicon is malformed.
    ///
    /// ```
    /// # use std::collections::HashMap;
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_types::Term;
    /// # fn word_counts(text: &str) -> HashMap<Term, u32> {
    /// #     let mut counts = HashMap::new();
    /// #     for word in text.split_whitespace() {
    /// #         *counts.entry(Term(word.to_string())).or_default() += 1;
    /// #     }
    /// #     counts
    /// # }
    /// use repo_reaper_inverted_file::InvertedFileLayout;
    ///
    /// # let source = tempfile::tempdir()?;
    /// # std::fs::write(source.path().join("a.rs"), "rust rust search")?;
    /// # std::fs::write(source.path().join("b.rs"), "rust")?;
    /// # let index = InvertedIndex::new(source.path(), word_counts, Some(source.path()));
    /// let export = tempfile::tempdir()?;
    /// let entries = InvertedFileLayout::write(&index, export.path())?;
    ///
    /// let layout = InvertedFileLayout::open(export.path())?;
    /// assert_eq!(layout.lexicon_entry("search"), Some(&entries[1]));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn open(index_dir: &Path) -> Result<Self, InvertedFileError> {
        let lexicon_path = index_dir.join(LEXICON_FILE);
        let postings_path = index_dir.join(POSTINGS_FILE);
        let lexicon_entries: Vec<LexiconEntry> =
            serde_json::from_slice(&fs::read(&lexicon_path).map_err(|source| {
                InvertedFileError::Io {
                    path: lexicon_path.clone(),
                    source,
                }
            })?)
            .map_err(|source| InvertedFileError::Json {
                path: lexicon_path,
                source,
            })?;
        let postings = fs::read(&postings_path).map_err(|source| InvertedFileError::Io {
            path: postings_path,
            source,
        })?;
        let lexicon = lexicon_entries
            .into_iter()
            .map(|entry| (entry.term.clone(), entry))
            .collect();

        Ok(Self { lexicon, postings })
    }

    /// Returns the number of distinct terms in the export.
    ///
    /// ```
    /// # use std::collections::HashMap;
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_types::Term;
    /// # fn word_counts(text: &str) -> HashMap<Term, u32> {
    /// #     let mut counts = HashMap::new();
    /// #     for word in text.split_whitespace() {
    /// #         *counts.entry(Term(word.to_string())).or_default() += 1;
    /// #     }
    /// #     counts
    /// # }
    /// # use repo_reaper_inverted_file::InvertedFileLayout;
    /// # let source = tempfile::tempdir()?;
    /// # std::fs::write(source.path().join("a.rs"), "rust rust search")?;
    /// # std::fs::write(source.path().join("b.rs"), "rust")?;
    /// # let index = InvertedIndex::new(source.path(), word_counts, Some(source.path()));
    /// // The indexed files contain "rust rust search" and "rust".
    /// # let export = tempfile::tempdir()?;
    /// # InvertedFileLayout::write(&index, export.path())?;
    /// let layout = InvertedFileLayout::open(export.path())?;
    /// assert_eq!(layout.lexicon_len(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn lexicon_len(&self) -> usize {
        self.lexicon.len()
    }

    /// Returns the lexicon entry for an exact, case-sensitive term, or `None` if the
    /// term is not in the export.
    ///
    /// This reads frequencies without decoding any postings.
    ///
    /// ```
    /// # use std::collections::HashMap;
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_types::Term;
    /// # fn word_counts(text: &str) -> HashMap<Term, u32> {
    /// #     let mut counts = HashMap::new();
    /// #     for word in text.split_whitespace() {
    /// #         *counts.entry(Term(word.to_string())).or_default() += 1;
    /// #     }
    /// #     counts
    /// # }
    /// # use repo_reaper_inverted_file::InvertedFileLayout;
    /// # let source = tempfile::tempdir()?;
    /// # std::fs::write(source.path().join("a.rs"), "rust rust search")?;
    /// # std::fs::write(source.path().join("b.rs"), "rust")?;
    /// # let index = InvertedIndex::new(source.path(), word_counts, Some(source.path()));
    /// // The indexed files contain "rust rust search" and "rust".
    /// # let export = tempfile::tempdir()?;
    /// # InvertedFileLayout::write(&index, export.path())?;
    /// let layout = InvertedFileLayout::open(export.path())?;
    /// let rust = layout.lexicon_entry("rust").unwrap();
    /// assert_eq!(rust.document_frequency, 2);
    /// assert_eq!(rust.collection_frequency, 3);
    /// assert_eq!(layout.lexicon_entry("Rust"), None);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn lexicon_entry(&self, term: &str) -> Option<&LexiconEntry> {
        self.lexicon.get(term)
    }

    fn encoded(&self, entry: &LexiconEntry) -> Result<&[u8], InvertedFileError> {
        let (start, end) = repo_reaper_position_kernel::posting_range(
            entry.offset,
            entry.byte_len,
            self.postings.len(),
        )
        .ok_or_else(|| InvertedFileError::Compression {
            term: entry.term.clone(),
            source: crate::compression::CompressionError::UnexpectedEof,
        })?;
        Ok(&self.postings[start..end])
    }

    /// Decodes the postings of an exact term, keyed by document ID.
    ///
    /// Returns `Ok(None)` if the term is not in the export. Only
    /// [`TermDocument::term_freq`] is meaningful in the result: the export has no
    /// document lengths, so every length is zero.
    ///
    /// # Errors
    ///
    /// Returns [`InvertedFileError::Compression`] if the entry points outside
    /// `postings.bin` or its postings do not decode.
    ///
    /// ```
    /// # use std::collections::HashMap;
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_types::Term;
    /// # fn word_counts(text: &str) -> HashMap<Term, u32> {
    /// #     let mut counts = HashMap::new();
    /// #     for word in text.split_whitespace() {
    /// #         *counts.entry(Term(word.to_string())).or_default() += 1;
    /// #     }
    /// #     counts
    /// # }
    /// # use repo_reaper_inverted_file::InvertedFileLayout;
    /// use std::path::Path;
    ///
    /// # let source = tempfile::tempdir()?;
    /// # std::fs::write(source.path().join("a.rs"), "rust rust search")?;
    /// # std::fs::write(source.path().join("b.rs"), "rust")?;
    /// # let index = InvertedIndex::new(source.path(), word_counts, Some(source.path()));
    /// // "a.rs" contains "rust rust search" and "b.rs" contains "rust".
    /// # let export = tempfile::tempdir()?;
    /// # InvertedFileLayout::write(&index, export.path())?;
    /// let layout = InvertedFileLayout::open(export.path())?;
    /// let postings = layout.postings_for("rust")?.unwrap();
    /// let a = index.doc_id(Path::new("a.rs")).unwrap();
    /// let b = index.doc_id(Path::new("b.rs")).unwrap();
    /// assert_eq!(postings[&a].term_freq(), 2);
    /// assert_eq!(postings[&b].term_freq(), 1);
    /// assert_eq!(layout.postings_for("missing")?, None);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn postings_for(
        &self,
        term: &str,
    ) -> Result<Option<BTreeMap<DocId, TermDocument>>, InvertedFileError> {
        let Some(entry) = self.lexicon.get(term) else {
            return Ok(None);
        };
        let postings =
            decode_postings(self.encoded(entry)?, entry.document_frequency).map_err(|source| {
                InvertedFileError::Compression {
                    term: term.to_string(),
                    source,
                }
            })?;
        Ok(Some(
            postings
                .into_iter()
                .map(|posting| {
                    (
                        posting.doc_id,
                        TermDocument::unfielded(0, posting.term_freq as usize),
                    )
                })
                .collect(),
        ))
    }

    /// Builds a skip table over the postings of an exact term, with `block_size`
    /// documents per block.
    ///
    /// Returns `Ok(None)` if the term is not in the export. The table is not
    /// stored, so each call scans all of the term's postings.
    /// Byte offsets in the table count from the term's first posting, not from the
    /// start of `postings.bin`.
    ///
    /// # Errors
    ///
    /// Returns [`InvertedFileError::Compression`] if `block_size` is zero or the
    /// postings are damaged.
    ///
    /// ```
    /// # use std::collections::HashMap;
    /// # use repo_reaper_index::InvertedIndex;
    /// # use repo_reaper_types::Term;
    /// # fn word_counts(text: &str) -> HashMap<Term, u32> {
    /// #     let mut counts = HashMap::new();
    /// #     for word in text.split_whitespace() {
    /// #         *counts.entry(Term(word.to_string())).or_default() += 1;
    /// #     }
    /// #     counts
    /// # }
    /// # use repo_reaper_inverted_file::InvertedFileLayout;
    /// # let source = tempfile::tempdir()?;
    /// # std::fs::write(source.path().join("a.rs"), "rust rust search")?;
    /// # std::fs::write(source.path().join("b.rs"), "rust")?;
    /// # let index = InvertedIndex::new(source.path(), word_counts, Some(source.path()));
    /// // "rust" occurs in two files, so blocks of one leave one block to skip to.
    /// # let export = tempfile::tempdir()?;
    /// # InvertedFileLayout::write(&index, export.path())?;
    /// let layout = InvertedFileLayout::open(export.path())?;
    /// let skips = layout.skip_table_for("rust", 1)?.unwrap();
    /// assert_eq!(skips.pointers().len(), 1);
    /// assert_eq!(skips.pointers()[0].ordinal, 1);
    /// assert_eq!(skips.pointers()[0].byte_offset, 3);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn skip_table_for(
        &self,
        term: &str,
        block_size: usize,
    ) -> Result<Option<SkipTable>, InvertedFileError> {
        let Some(entry) = self.lexicon.get(term) else {
            return Ok(None);
        };
        SkipTable::build(self.encoded(entry)?, entry.document_frequency, block_size)
            .map(Some)
            .map_err(|source| InvertedFileError::Compression {
                term: term.to_string(),
                source,
            })
    }
}

/// Compresses the frequencies of every term in memory, without writing files.
///
/// Each list has the same bytes that [`InvertedFileLayout::write`] would store for
/// the term. Positions are omitted.
///
/// # Errors
///
/// Returns [`InvertedFileError::Compression`] for the first term found with a
/// frequency, or a total frequency, that is out of range.
///
/// ```
/// # use std::collections::HashMap;
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_types::Term;
/// # fn word_counts(text: &str) -> HashMap<Term, u32> {
/// #     let mut counts = HashMap::new();
/// #     for word in text.split_whitespace() {
/// #         *counts.entry(Term(word.to_string())).or_default() += 1;
/// #     }
/// #     counts
/// # }
/// use repo_reaper_inverted_file::materialize_compressed_postings;
///
/// let source = tempfile::tempdir()?;
/// std::fs::write(source.path().join("a.rs"), "rust rust search")?;
/// std::fs::write(source.path().join("b.rs"), "rust")?;
/// let index = InvertedIndex::new(source.path(), word_counts, Some(source.path()));
///
/// let lists = materialize_compressed_postings(&index)?;
/// assert_eq!(lists.len(), 2);
/// let frequencies: Vec<_> =
///     lists["rust"].decode()?.iter().map(|posting| posting.term_freq).collect();
/// assert_eq!(frequencies, [2, 1]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn materialize_compressed_postings(
    index: &InvertedIndex,
) -> Result<HashMap<Term, CompressedPostingList>, InvertedFileError> {
    index
        .postings_iter()
        .map(|(term, documents)| {
            CompressedPostingList::from_frequencies(documents)
                .map(|compressed| (term.clone(), compressed))
                .map_err(|source| InvertedFileError::Compression {
                    term: term.0.clone(),
                    source,
                })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use repo_reaper_index::InvertedIndex;
    use repo_reaper_types::Term;

    use super::{InvertedFileLayout, materialize_compressed_postings};

    #[test]
    fn compressed_postings_are_smaller_than_plain_doc_frequency_pairs() {
        let index =
            InvertedIndex::from_documents(&[("a.rs", &[("rust", 2)]), ("b.rs", &[("rust", 1)])]);
        let compressed = materialize_compressed_postings(&index).unwrap();
        let rust = compressed.get(&Term("rust".to_string())).unwrap();

        assert!(rust.bytes().len() < 2 * std::mem::size_of::<(u32, u32)>());
    }

    #[test]
    fn inverted_file_loads_lexicon_before_posting_lookup() {
        let index_dir = tempfile::tempdir().unwrap();
        let index =
            InvertedIndex::from_documents(&[("a.rs", &[("rust", 2)]), ("b.rs", &[("search", 1)])]);
        InvertedFileLayout::write(&index, index_dir.path()).unwrap();

        let layout = InvertedFileLayout::open(index_dir.path()).unwrap();

        assert_eq!(layout.lexicon_len(), 2);
        assert!(layout.lexicon_entry("rust").is_some());
        assert!(layout.postings_for("rust").unwrap().is_some());
    }

    #[test]
    fn checked_ranges_and_pinned_frequency_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let index =
            InvertedIndex::from_documents(&[("a", &[("b", 128), ("a", 1)]), ("b", &[("a", 3)])]);
        let entries = InvertedFileLayout::write(&index, dir.path()).unwrap();
        assert_eq!(entries[0].collection_frequency, 4);
        assert_eq!((entries[1].offset, entries[1].byte_len), (6, 4));
        let mut layout = InvertedFileLayout::open(dir.path()).unwrap();
        assert_eq!(layout.postings, [0, 1, 0, 1, 3, 0, 0, 128, 1, 0]);
        for (offset, byte_len) in [(u64::MAX, 1), (1, u64::MAX), (9, 2)] {
            let entry = layout.lexicon.get_mut("b").unwrap();
            entry.offset = offset;
            entry.byte_len = byte_len;
            assert!(layout.postings_for("b").is_err());
            assert!(layout.skip_table_for("b", 2).is_err());
        }
    }
}
