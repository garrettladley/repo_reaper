#![no_main]

use std::collections::HashSet;

use libfuzzer_sys::fuzz_target;
use repo_reaper_corpus::{IndexCorpus, IndexCorpusDocument, IndexCorpusScan};
use repo_reaper_index::InvertedIndex;
use repo_reaper_reader::IndexMode;
use repo_reaper_tokenizer::{Config, FieldAnalyzer};
use repo_reaper_types::DocumentField;
use rust_stemmers::{Algorithm, Stemmer};

struct Corpus(Vec<IndexCorpusDocument>);

impl IndexCorpus for Corpus {
    fn scan(&self) -> IndexCorpusScan {
        IndexCorpusScan {
            documents: self.0.clone(),
            skipped_documents: Vec::new(),
        }
    }
}

fuzz_target!(|input: &[u8]| {
    if input.len() > 4096 {
        return;
    }
    let config = Config {
        n_grams: 1,
        stemmer: Stemmer::create(Algorithm::English),
        stop_words: HashSet::new(),
    };
    let text = String::from_utf8_lossy(input);
    let docs = text
        .splitn(4, '\0')
        .enumerate()
        .map(|(n, content)| IndexCorpusDocument {
            path: format!("src/doc{n}.text").into(),
            file_size_bytes: content.len() as u64,
            content: content.to_owned(),
        })
        .collect();
    let corpus = Corpus(docs);
    let build = |keep: Option<&HashSet<&str>>| {
        InvertedIndex::with_terms(&corpus, &config, IndexMode::Lexical, keep).index
    };
    let full = build(None);
    let mut selected = HashSet::new();
    for doc in &corpus.0 {
        let id = full.doc_id(&doc.path).unwrap();
        let expected = FieldAnalyzer::Code.analyze(&doc.content, &config);
        let mut actual = vec![None; expected.len()];
        for (term, list) in full.postings_iter() {
            if let Some(points) = list
                .get(&id)
                .and_then(|row| row.field_positions(DocumentField::Content))
            {
                for pos in points.positions() {
                    assert!(actual[pos as usize].replace(term.0.as_str()).is_none());
                    if pos % 2 == 0 {
                        selected.insert(term.0.as_str());
                    }
                }
            }
        }
        assert!(
            actual
                .into_iter()
                .eq(expected.iter().map(|t| Some(t.as_str())))
        );
    }
    let projected = build(Some(&selected));
    assert_eq!(projected.vocabulary_size(), selected.len());
    for (term, list) in full.postings_iter() {
        assert_eq!(
            projected.get_postings(term),
            selected.contains(term.0.as_str()).then_some(list)
        );
    }
});
