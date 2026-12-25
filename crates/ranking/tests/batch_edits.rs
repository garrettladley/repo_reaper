//! Batches can contain repeated writes. Compare their visible state by path.
use std::{
    collections::{BTreeMap, HashSet},
    path::PathBuf,
};

use repo_reaper_corpus::{IndexCorpus, IndexCorpusDocument, IndexCorpusScan};
use repo_reaper_documents::DocumentRegistry;
use repo_reaper_index::InvertedIndex;
use repo_reaper_query::AnalyzedQuery;
use repo_reaper_ranking::RankingAlgo;
use repo_reaper_reader::IndexMode;
use repo_reaper_tokenizer::{Config, n_gram_transform};
use rust_stemmers::{Algorithm, Stemmer};

#[derive(Default)]
struct Source(BTreeMap<PathBuf, IndexCorpusDocument>);

impl IndexCorpus for Source {
    fn scan(&self) -> IndexCorpusScan {
        IndexCorpusScan {
            documents: self.0.values().cloned().collect(),
            skipped_documents: Vec::new(),
        }
    }
}

fn doc(id: u8, n: u8) -> IndexCorpusDocument {
    let path = format!("src/unit{}.custom", id % 6).into();
    let content = "shared words ".repeat(usize::from(n % 4))
        + if n & 1 == 0 { "openGate" } else { "closeGate" };
    IndexCorpusDocument {
        path,
        file_size_bytes: content.len() as u64,
        content,
    }
}

fn matches_rebuild(actual: &InvertedIndex, rebuilt: &InvertedIndex, config: &Config) -> bool {
    if actual.corpus_stats(20) != rebuilt.corpus_stats(20) {
        return false;
    }
    for (term, list) in rebuilt.postings_iter() {
        let Some(found) = actual.get_postings(term) else {
            return false;
        };
        if list.len() != found.len() {
            return false;
        }
        for (id, row) in list {
            let path = &rebuilt.document(id).unwrap().path;
            if actual.doc_id(path).and_then(|key| found.get(&key)) != Some(row) {
                return false;
            }
        }
    }
    let query = AnalyzedQuery::new_code_search("openGate shared", config);
    RankingAlgo::Code.rank(actual, &query, 3) == RankingAlgo::Code.rank(rebuilt, &query, 3)
}

fn check_batches(raw: &[u8], mode: IndexMode) -> bool {
    let config = Config {
        n_grams: 1,
        stop_words: HashSet::new(),
        stemmer: Stemmer::create(Algorithm::English),
    };
    let mut source = Source::default();
    let build = |s: &Source| {
        if mode == IndexMode::Plain {
            InvertedIndex::from_corpus(s, |text| n_gram_transform(text, &config)).index
        } else {
            InvertedIndex::with_mode(s, &config, mode).index
        }
    };
    let mut actual = build(&source);
    for batch in raw.chunks(9).take(4) {
        let removed: Vec<_> = batch
            .iter()
            .filter(|&&x| x % 4 == 0)
            .map(|&x| doc(x / 4, x).path)
            .collect();
        let changed: Vec<_> = batch
            .iter()
            .filter(|&&x| x % 4 != 0)
            .map(|&x| doc(x / 4, x))
            .collect();
        for p in &removed {
            source.0.remove(p);
        }
        for d in &changed {
            source.0.insert(d.path.clone(), d.clone());
        }
        let rebuilt = build(&source);
        let catalog = DocumentRegistry::from_records(actual.documents().cloned()).unwrap();
        let (mut projected, mut overlay) =
            InvertedIndex::project_changes(catalog, &removed, changed.clone(), &config, mode);
        let terms = actual
            .postings_iter()
            .chain(rebuilt.postings_iter())
            .map(|(term, _)| term)
            .collect::<HashSet<_>>();
        for term in terms {
            if let Some(rows) = overlay.resolve(term, actual.get_postings(term).cloned())
                && !projected.load_term(term.clone(), rows)
            {
                return false;
            }
        }
        actual.replace_batch(&removed, changed, &config, mode);
        if !matches_rebuild(&actual, &rebuilt, &config)
            || !matches_rebuild(&projected, &rebuilt, &config)
        {
            return false;
        }
    }
    true
}

quickcheck::quickcheck! {
    fn edited_index_matches_a_rebuild(raw: Vec<u8>, which: u8) -> bool {
        let modes = [IndexMode::Plain, IndexMode::Lexical, IndexMode::Ranked, IndexMode::Fielded];
        check_batches(&raw, modes[usize::from(which) % modes.len()])
    }
}
