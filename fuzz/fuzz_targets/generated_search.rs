//! Replay bytes: one selector, then little-endian case ID and seed. Missing
//! bytes are zero, so even a one- or two-byte minimized input is useful.
#![no_main]

use std::{collections::BTreeMap, path::Path, sync::OnceLock};

use libfuzzer_sys::fuzz_target;
use repo_reaper_index::InvertedIndex;
use repo_reaper_query::AnalyzedQuery;
use repo_reaper_ranking::{RankingAlgo, RankingAlgorithm};
use repo_reaper_reader::IndexMode;
use repo_reaper_regex_search::{CorpusDocument, RegexCorpus, TrigramIndex, signature_admits};
use repo_reaper_tokenizer::Config;
use repo_reaper_workload::synthetic::{File, MIN_BYTES, agent_task, generate};
use rust_stemmers::{Algorithm, Stemmer};

struct Tree<'a>(&'a [File]);

impl RegexCorpus for Tree<'_> {
    fn documents(&self) -> Vec<CorpusDocument> {
        self.0
            .iter()
            .map(|file| CorpusDocument {
                path: file.path.as_str().into(),
                content: file.content.clone(),
            })
            .collect()
    }

    fn read_document(&self, path: &Path) -> Option<String> {
        self.0
            .iter()
            .find(|file| Path::new(&file.path) == path)
            .map(|file| file.content.clone())
    }
}

fn indexed(files: &[File], query: &str, literal: bool) {
    let index = TrigramIndex::with_corpus(Tree(files));
    let result = if literal {
        index.search_literal(query)
    } else {
        index.search_regex(query).unwrap()
    };
    let mut matches = result.matches.into_iter();
    let escaped;
    let pattern = if literal {
        escaped = regex::escape(query);
        escaped.as_str()
    } else {
        query
    };
    let re = regex::Regex::new(pattern).unwrap();
    let mut docs = files.iter().collect::<Vec<_>>();
    docs.sort_unstable_by_key(|f| Path::new(&f.path));
    for doc in docs {
        let mut offset = 0;
        let mut line = 1;
        let mut line_at = |at| {
            line += doc.content.as_bytes()[offset..at]
                .iter()
                .filter(|&&b| b == b'\n')
                .count();
            offset = at;
            line
        };
        let mut direct = re.find_iter(&doc.content).peekable();
        if direct.peek().is_some() {
            assert!(signature_admits(pattern, &doc.content));
        }
        for expected in direct {
            let actual = matches.next().expect("dropped a generated hit");
            assert_eq!(actual.path, Path::new(&doc.path));
            assert_eq!(actual.byte_range, expected.range());
            assert_eq!(actual.line_range.start().get(), line_at(expected.start()));
            assert_eq!(actual.line_range.end().get(), line_at(expected.end()));
            assert_eq!(actual.matched_text, expected.as_str());
        }
    }
    assert!(matches.next().is_none());
}

fn ranked(files: &[File], text: &str, selector: u8) {
    static CONFIG: OnceLock<Config> = OnceLock::new();
    let config = CONFIG.get_or_init(|| Config {
        n_grams: 1,
        stemmer: Stemmer::create(Algorithm::English),
        stop_words: Default::default(),
    });
    let rows = files
        .iter()
        .map(|file| (file.path.as_str().into(), vec![file.content.as_str()]))
        .collect::<BTreeMap<_, _>>();
    let mut index = InvertedIndex::from_documents(&[]);
    index.add_regions(&rows, config, IndexMode::Lexical, None);
    let query = AnalyzedQuery::new_code_search(text, config);
    let ranker = if selector & 8 == 0 {
        RankingAlgo::Code
    } else {
        RankingAlgo::BM25Proximity(Default::default(), Default::default())
    };
    let k = usize::from((selector >> 4) % 9) + 1;
    let mut expected = ranker.score(&index, &query).0;
    for row in &mut expected {
        let id = index.doc_id(&row.doc_path).unwrap();
        row.score += index.document(id).unwrap().quality_signals.prior_score();
    }
    expected.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.doc_path.cmp(&b.doc_path))
    });
    let actual = ranker
        .rank(&index, &query, k)
        .map(|s| s.0)
        .unwrap_or_default();
    assert_eq!(actual.len(), expected.len().min(k));
    for (got, want) in actual.iter().zip(&expected) {
        assert_eq!(got.doc_path, want.doc_path);
        assert_eq!(got.score.to_bits(), want.score.to_bits());
    }
}

fuzz_target!(|input: &[u8]| {
    let mut bytes = [0; 17];
    let len = input.len().min(bytes.len());
    bytes[..len].copy_from_slice(&input[..len]);
    let selector = bytes[0];
    let id = u64::from_le_bytes(bytes[1..9].try_into().unwrap());
    let seed = u64::from_le_bytes(bytes[9..].try_into().unwrap());
    let budget = MIN_BYTES << (selector >> 6);
    if selector & 4 != 0 {
        let task = agent_task(seed, id, budget);
        let step = &task.steps[usize::from(selector & 3) * 2 + usize::from(selector >> 5 & 1)];
        match step.mode {
            "ranked" => ranked(&task.files, &step.query, selector),
            "literal" => indexed(&task.files, &step.query, true),
            "regex" => indexed(&task.files, &step.query, false),
            _ => unreachable!(),
        }
    } else {
        let case = generate(seed, id, budget);
        match selector & 3 {
            0 => indexed(&case.files, &case.literal, true),
            1 => indexed(&case.files, &case.regex, false),
            _ => ranked(&case.files, &case.query, selector),
        }
    }
});
