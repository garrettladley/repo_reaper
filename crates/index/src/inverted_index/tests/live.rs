use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use repo_reaper_corpus::IndexCorpusDocument;
use repo_reaper_postings::{OwnedPostingList, TermDocument};
use repo_reaper_reader::IndexMode;
use repo_reaper_tokenizer::Config;
use repo_reaper_types::{DocId, DocumentField, Term};

use super::{TestIndex, identity_transform};

fn source(path: &str, text: &str) -> IndexCorpusDocument {
    IndexCorpusDocument {
        path: path.into(),
        content: text.into(),
        file_size_bytes: text.len() as u64,
    }
}

fn same(expected: &TestIndex, actual: &TestIndex) {
    assert_eq!(expected.postings, actual.postings);
    assert_eq!(expected.num_docs(), actual.num_docs());
    assert_eq!(expected.total_token_count(), actual.total_token_count());
    for field in DocumentField::ALL {
        assert_eq!(
            expected.avg_field_length(field).to_bits(),
            actual.avg_field_length(field).to_bits()
        );
    }
    for doc in expected.documents() {
        assert_eq!(Some(doc.id), actual.doc_id(&doc.path));
        assert_eq!(Some(doc), actual.document(doc.id));
        assert_eq!(
            expected.document_norm(doc.id).map(f64::to_bits),
            actual.document_norm(doc.id).map(f64::to_bits)
        );
    }
}

#[test]
fn preparation_is_derived_and_independent_of_clones_and_snapshots() {
    let cfg = Config::default();
    let mut index = TestIndex::from_documents(&[
        ("old", &[("retire", 1)]),
        ("stay", &[("keep", 4), ("common", 2)]),
        ("edit", &[("common", 1), ("", 3), ("a\0é", 1)]),
    ]);
    index.remove_document(Path::new("old"));
    let bytes = serde_json::to_vec(&index).unwrap();
    index.prepare_updates();
    index.prepare_updates();
    assert_eq!(bytes, serde_json::to_vec(&index).unwrap());
    let mut expected: TestIndex = serde_json::from_slice(&bytes).unwrap();
    assert!(expected.updates.is_none());
    let mut live = index.clone();
    for value in [&mut expected, &mut live] {
        value.replace_batch(
            &[],
            vec![source("edit", "common common z")],
            &cfg,
            IndexMode::Plain,
        );
    }
    same(&expected, &live);
    assert_eq!(bytes, serde_json::to_vec(&index).unwrap());
    live.clear_update_cache();
    assert!(live.updates.is_none());
    same(&expected, &live);
}

#[test]
fn loading_terms_regions_and_path_updates_keep_reverse_memberships() {
    let cfg = Config::default();
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("demo.rs");
    let mut expected = TestIndex::from_documents(&[("a", &[("shared", 1)])]);
    let mut live = expected.clone();
    live.prepare_updates();
    let candidates = BTreeMap::from([(file.clone(), vec!["partA shared", "partB"])]);
    for index in [&mut expected, &mut live] {
        index.add_regions(&candidates, &cfg, IndexMode::Ranked, None);
        let term = Term("additional".into());
        let list = OwnedPostingList::new(
            index
                .documents()
                .map(|d| (d.id, TermDocument::unfielded(d.token_length, 1)))
                .collect(),
        );
        assert!(index.load_term(term.clone(), list.clone()));
        assert!(!index.load_term(term, list));
        index.remove_document(Path::new("a"));
    }
    same(&expected, &live);
    std::fs::write(&file, "fn main() { /* shared */ }").unwrap();
    for index in [&mut expected, &mut live] {
        index.update_fielded(&file, &cfg);
    }
    same(&expected, &live);
    std::fs::write(&file, "next shared").unwrap();
    for index in [&mut expected, &mut live] {
        index.update(&file, &identity_transform);
    }
    same(&expected, &live);
    std::fs::remove_file(&file).unwrap();
    for index in [&mut expected, &mut live] {
        index.update(&file, &identity_transform);
    }
    same(&expected, &live);
    assert_eq!(live.vocabulary_size(), 0);
}

#[test]
fn sparse_ids_do_not_require_a_table_of_max_id_size() {
    let doc = TestIndex::from_documents(&[("z", &[("term", 1)])]);
    let mut metadata = doc.documents().next().unwrap().clone();
    metadata.id = DocId::from_u32(u32::MAX - 2);
    let postings = [(
        Term("term".into()),
        OwnedPostingList::new(vec![(metadata.id, TermDocument::unfielded(1, 1))]),
    )]
    .into();
    let registry = repo_reaper_documents::DocumentRegistry::from_records([metadata]).unwrap();
    let mut index = TestIndex::from_parts(postings, registry);
    index.prepare_updates();
    index.remove_document(Path::new("z"));
    assert_eq!(index.vocabulary_size(), 0);
    assert_eq!(index.num_docs(), 0);
}

quickcheck::quickcheck! {
    fn sparse_batches_match_full_vocabulary_scans(edits: Vec<u8>, lexical: bool) -> bool {
        let cfg = Config::default();
        let mut expected = TestIndex::from_documents(&[
            ("a", &[("old", 1), ("shared", 1)]),
            ("b", &[("shared", 3)]),
        ]);
        let mut live = expected.clone();
        live.prepare_updates();
        let paths = ["a", "b", "c", "source/δ", "d", "e", "f"];
        let texts = ["", "z", "new shared shared", "old", "Δοκιμή", "z z z", "é_設定"];
        let mode = if lexical { IndexMode::Lexical } else { IndexMode::Plain };
        for batch in edits.chunks(5) {
            let mut drop_paths: Vec<PathBuf> = vec![];
            let mut changed = vec![];
            for n in batch.iter().copied().map(usize::from) {
                let path = paths[(n >> 1) % paths.len()];
                if n % 4 == 0 {
                    drop_paths.push(path.into());
                }
                if n % 8 != 0 {
                    changed.push(source(path, texts[(n >> 4) % texts.len()]));
                }
            }
            expected.replace_batch(&drop_paths, changed.clone(), &cfg, mode);
            live.replace_batch(&drop_paths, changed, &cfg, mode);
            same(&expected, &live);
            if batch[0] % 17 == 0 {
                live.clear_update_cache();
                live.prepare_updates();
            }
        }
        true
    }

    fn sparse_overlay_matches_discard_then_upsert(old: u64, removed: u64, new: u64, wide: bool) -> bool {
        let key = Term("mixed".into());
        let ids = |mask: u64| (0..64).filter(move |i| mask & (1 << i) != 0).map(DocId::from_u32);
        let mut base: OwnedPostingList = ids(old)
            .chain((64..if wide { 320 } else { 64 }).map(DocId::from_u32))
            .map(|i| (i, TermDocument::unfielded(3, 1)))
            .collect();
        let changes: OwnedPostingList = ids(new)
            .map(|i| (i, TermDocument::unfielded(3, 2)))
            .collect();
        let mut overlay = super::super::PostingOverlay {
            retired: ids(removed).collect(),
            additions: [(key.clone(), changes.clone())].into(),
        };
        let actual = overlay.resolve(&key, Some(base.clone()));
        base.discard(&overlay.retired);
        base.upsert_all(changes);
        actual == (!base.is_empty()).then_some(base)
    }
}
