//! Index candidates must include every document the regex matches.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

use quickcheck::{Arbitrary, Gen, quickcheck};
use regex::Regex;
use repo_reaper_regex_search::{
    CorpusDocument, MmapRegexPostings, RegexCorpus, TrigramIndex, plan_pattern, signature_admits,
};

const ATOMS: [&str; 16] = [
    "a", "b", "c", "ab", "abc", "bca", "é", "[ab]", "[^a]", ".", r"\w", r"\x61", "(ab|bc)",
    "(?:c|)", "(?i:Ab)", r"\b",
];
const QUANTIFIERS: [&str; 8] = ["", "", "", "+", "*", "?", "{2}", "{1,3}"];
const FLAGS: [&str; 5] = ["", "", "(?i)", "(?x)", "(?mi)"];

#[derive(Debug, Clone)]
struct Pattern {
    flags: &'static str,
    parts: Vec<(&'static str, &'static str)>,
}

impl Pattern {
    fn text(&self) -> String {
        let parts = self
            .parts
            .iter()
            .map(|(atom, quantifier)| format!("(?:{atom}){quantifier}"));
        format!("{}{}", self.flags, parts.collect::<String>())
    }
}

impl Arbitrary for Pattern {
    fn arbitrary(g: &mut Gen) -> Self {
        let len = usize::arbitrary(g) % 6 + 1;
        Self {
            flags: g.choose(&FLAGS).unwrap(),
            parts: (0..len)
                .map(|_| (*g.choose(&ATOMS).unwrap(), *g.choose(&QUANTIFIERS).unwrap()))
                .collect(),
        }
    }

    fn shrink(&self) -> Box<dyn Iterator<Item = Self>> {
        let flags = self.flags;
        let shorter = (0..self.parts.len()).map({
            let parts = self.parts.clone();
            move |index| {
                let mut parts = parts.clone();
                parts.remove(index);
                Self { flags, parts }
            }
        });
        Box::new(shorter)
    }
}

#[derive(Debug, Clone)]
struct Text(String);

impl Arbitrary for Text {
    fn arbitrary(g: &mut Gen) -> Self {
        let len = usize::arbitrary(g) % 24;
        Self(
            (0..len)
                .map(|_| {
                    *g.choose(&['a', 'b', 'c', 'A', 'B', 'é', ' ', '\n'])
                        .unwrap()
                })
                .collect(),
        )
    }

    fn shrink(&self) -> Box<dyn Iterator<Item = Self>> {
        Box::new(self.0.shrink().map(Self))
    }
}

struct Corpus(BTreeMap<PathBuf, String>);

impl RegexCorpus for Corpus {
    fn documents(&self) -> Vec<CorpusDocument> {
        self.0
            .iter()
            .map(|(path, content)| CorpusDocument {
                path: path.clone(),
                content: content.clone(),
            })
            .collect()
    }

    fn read_document(&self, path: &Path) -> Option<String> {
        self.0.get(path).cloned()
    }
}

quickcheck! {
    fn candidates_include_every_match(pattern: Pattern, texts: Vec<Text>, removed: usize) -> bool {
        let pattern = pattern.text();
        let regex = Regex::new(&pattern).unwrap();
        let mut documents = texts
            .into_iter()
            .enumerate()
            .map(|(id, text)| (PathBuf::from(format!("{id:04}")), text.0))
            .collect::<BTreeMap<_, _>>();
        let mut index = TrigramIndex::with_corpus(Corpus(documents.clone()));
        if !documents.is_empty() {
            let path = documents.keys().nth(removed % documents.len()).unwrap().clone();
            index.remove_document(&path);
            documents.remove(&path);
        }

        let matching = documents
            .iter()
            .filter(|(_, content)| regex.is_match(content))
            .map(|(path, _)| index.doc_id(path).unwrap())
            .collect::<BTreeSet<_>>();
        let all = documents
            .keys()
            .map(|path| index.doc_id(path).unwrap())
            .collect::<Vec<_>>();

        let directory = tempfile::tempdir().unwrap();
        index.write_mmap_postings(directory.path()).unwrap();
        let on_disk = MmapRegexPostings::open(directory.path())
            .unwrap()
            .planned_candidates_for_regex_plan(&plan_pattern(&pattern), &all)
            .unwrap()
            .candidates;

        matching.is_subset(&index.candidates_for_regex(&pattern))
            && matching.is_subset(&index.experimental_masked_candidates_for_regex(&pattern))
            && matching.is_subset(&on_disk)
            && documents.values().all(|text| !regex.is_match(text) || signature_admits(&pattern, text))
    }
}
