//! Field evidence for code navigation, including long issue descriptions.

use std::collections::{HashMap, HashSet};

use repo_reaper_documents::{DocumentMetadata, DocumentRole};
use repo_reaper_index::{PostingList, RankedIndexReader, TermDocument, idf};
use repo_reaper_query::{AnalyzedQuery, QueryTerm, QueryTermProvenance};
use repo_reaper_tokenizer::{lexemes, tokenize_identifier};
use repo_reaper_types::{DocId, DocumentField, Term};

use crate::{FieldContribution, ScoreAccumulator, TermExplanation, selection::Candidate};

pub const MAX_TERMS: usize = 128;

#[derive(Clone, Copy)]
struct Weights {
    body: f64,
    quoted: f64,
}

// A title and its named symbols distinguish files. Within a file,
// reproduction details in the body help distinguish nearby occurrences.
const FILE: Weights = Weights {
    body: 0.10,
    quoted: 2.50,
};
const PASSAGE: Weights = Weights {
    body: 0.16,
    quoted: 1.55,
};

/// Integer weights keep window updates exact and independent of summation order.
pub fn passage_terms<'a>(
    index: &impl RankedIndexReader,
    query: &'a AnalyzedQuery,
) -> impl ExactSizeIterator<Item = (&'a str, u16)> {
    Plan::weighted(index, query, PASSAGE)
        .terms
        .into_iter()
        .map(|ev| {
            let weight = (ev.weight * ev.idf * 64.0)
                .round()
                .clamp(1.0, f64::from(u16::MAX));
            (ev.term.0.as_str(), weight as u16)
        })
}

#[derive(Default)]
struct Mention {
    in_title: bool,
    symbol: bool,
}

#[derive(Default)]
struct Names {
    title: HashSet<String>,
    exact: HashMap<String, Mention>,
    quoted: HashSet<String>,
    multiline: bool,
    named_symbol: bool,
    wants_docs: bool,
    wants_tests: bool,
    wants_config: bool,
    wants_resources: bool,
    paths: HashMap<String, Vec<String>>,
}

fn named_symbol(word: &str) -> bool {
    word.contains('_')
        || word
            .as_bytes()
            .windows(2)
            .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase())
}

impl Names {
    fn parse(text: &str) -> Self {
        let mut lines = text.lines().filter(|s| !s.trim().is_empty()).peekable();
        let first = lines.next().unwrap_or(text);
        let mut names = Names {
            multiline: lines.peek().is_some(),
            ..Names::default()
        };
        let title = lexemes(first).map(|word| (word, true));
        let rest = lines.flat_map(lexemes).map(|word| (word, false));
        for (word, in_title) in title.chain(rest) {
            let lower = word.to_lowercase();
            if in_title {
                names.note_title(word, &lower);
            }
            let entry = names.exact.entry(lower).or_default();
            entry.in_title |= in_title;
            let symbol = named_symbol(word);
            names.named_symbol |= symbol;
            entry.symbol |= symbol
                || word
                    .as_bytes()
                    .windows(2)
                    .any(|w| w[0].is_ascii_alphabetic() && w[1].is_ascii_digit());
        }
        for quoted in text.split('`').skip(1).step_by(2).filter(|s| s.len() <= 96) {
            names.quoted.extend(lexemes(quoted).map(str::to_lowercase));
        }
        for reference in text
            .split(|c: char| {
                !(repo_reaper_tokenizer::identifier::is_lexeme_char(c)
                    || matches!(c, '/' | '\\' | '.'))
            })
            .filter(|s| s.contains('.') && s.len() < 1024)
            .take(128)
        {
            let path = reference.trim_matches(['.', '/', '\\']).replace('\\', "/");
            let file = path.rsplit('/').next().unwrap_or_default();
            if let Some((stem, ext)) = file.rsplit_once('.')
                && !stem.is_empty()
                && ext.bytes().any(|c| c.is_ascii_alphabetic())
            {
                names.paths.entry(file.to_owned()).or_default().push(path);
            }
        }
        names
    }

    fn note_title(&mut self, word: &str, lower: &str) {
        match lower {
            "docs" | "documentation" | "readme" | "tutorial" | "changelog" => {
                self.wants_docs = true
            }
            "translations" | "translation" | "locale" | "i18n" | "localization" | "lockfile" => {
                self.wants_resources = true
            }
            "test" | "tests" | "spec" | "specs" | "fixtures" => self.wants_tests = true,
            "config" | "configuration" | "configure" | "settings" | "manifest" => {
                self.wants_config = true
            }
            _ => {}
        }
        if self.multiline
            && let Some(tokens) = tokenize_identifier(word)
        {
            self.title.extend([tokens.exact, tokens.compound]);
            self.title.extend(tokens.parts);
        }
    }

    fn importance(&self, term: &str, query_term: &QueryTerm, weights: Weights) -> f64 {
        if query_term.provenance != QueryTermProvenance::Original {
            return query_term.weight;
        }
        let mut weight = 1.0 + 0.30 * f64::from(query_term.frequency.min(10)).ln();
        if self.multiline && !self.title.contains(term) {
            weight *= weights.body;
        }
        let quoted = self.quoted.contains(term);
        if quoted {
            weight *= weights.quoted;
        }
        match self.exact.get(term).map(|m| m.symbol) {
            Some(true) => weight *= 1.9,
            None => weight *= 0.55,
            Some(false) => {}
        }
        if !quoted && (term.len() < 3 || term.bytes().all(|b| b.is_ascii_digit())) {
            weight *= 0.25;
        }
        if !term.chars().any(char::is_alphanumeric) {
            weight *= 0.05;
        }
        weight * (query_term.weight / f64::from(query_term.frequency))
    }

    #[inline]
    fn context_weight(&self, metadata: &DocumentMetadata) -> f64 {
        let base = self.role_weight(metadata);
        if self.paths.is_empty() {
            return base;
        }
        self.path_weight(&metadata.path, base)
    }

    fn path_weight(&self, path: &std::path::Path, base: f64) -> f64 {
        let Some(references) = path
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|name| self.paths.get(name))
        else {
            return base;
        };
        let qualified = references.iter().any(|reference| {
            reference.contains('/')
                && (path.ends_with(reference)
                    || (path.components().nth(1).is_some()
                        && std::path::Path::new(reference).ends_with(path)))
        });
        let boost = if qualified { 1.8 } else { 1.15 };
        if self.multiline { base * boost } else { boost }
    }

    #[inline]
    fn role_weight(&self, metadata: &DocumentMetadata) -> f64 {
        let flags = &metadata.quality_signals;
        if flags.generated || flags.vendor {
            return 0.25;
        }
        if flags.test {
            return if self.wants_tests { 1.15 } else { 0.30 };
        }
        match flags.role {
            DocumentRole::History => return if self.wants_docs { 1.0 } else { 0.18 },
            DocumentRole::Documentation => return if self.wants_docs { 1.15 } else { 0.30 },
            DocumentRole::Example => return 0.55,
            DocumentRole::Resource => return if self.wants_resources { 1.1 } else { 0.18 },
            DocumentRole::Source => {}
        }
        if flags.config_or_manifest {
            return if self.wants_config { 1.05 } else { 0.55 };
        }
        1.0
    }
}

struct Evidence<'a> {
    term: &'a Term,
    provenance: QueryTermProvenance,
    heading: bool,
    df: usize,
    idf: f64,
    weight: f64,
}

pub(crate) struct Plan<'a> {
    names: Names,
    terms: Vec<Evidence<'a>>,
    average: f64,
    broad: bool,
}

impl<'a> Plan<'a> {
    pub(crate) fn new(index: &impl RankedIndexReader, query: &'a AnalyzedQuery) -> Self {
        Self::weighted(index, query, FILE)
    }

    fn weighted(
        index: &impl RankedIndexReader,
        query: &'a AnalyzedQuery,
        weights: Weights,
    ) -> Self {
        let names = Names::parse(query.original_text());
        let broad = !names.multiline
            && names.exact.len() >= 4
            && names.quoted.is_empty()
            && !names.named_symbol
            && query.intent() == repo_reaper_query::QueryIntent::NaturalLanguage;
        // In a short list of keywords no single filename represents the
        // whole request. Use a heading for prose, issues and inline code.
        let use_heading = names.multiline || names.exact.len() >= 4 || !names.quoted.is_empty();
        let mut terms = query
            .terms()
            .filter_map(|(term, info)| {
                let df = index.doc_freq(term);
                if df == 0 {
                    return None;
                }
                Some(Evidence {
                    term,
                    provenance: info.provenance,
                    heading: use_heading && names.exact.get(&term.0).is_some_and(|m| m.in_title),
                    df,
                    idf: idf(index.num_docs(), df).clamp(0.10, 7.0),
                    weight: names.importance(&term.0, info, weights),
                })
            })
            .collect::<Vec<_>>();
        if terms.len() > MAX_TERMS {
            terms.select_nth_unstable_by(MAX_TERMS, |a, b| {
                (b.weight * b.idf)
                    .total_cmp(&(a.weight * a.idf))
                    .then(a.term.cmp(b.term))
            });
            terms.truncate(MAX_TERMS);
            terms.sort_unstable_by_key(|t| t.term);
        }
        Self {
            names,
            broad,
            terms,
            average: index.avg_doc_length().max(1.0),
        }
    }
}

const STEM_BOOST: f64 = 4.0 / 3.0;

fn matches_stem(doc: &DocumentMetadata, term: &str) -> bool {
    doc.path
        .file_stem()
        .and_then(|s| s.to_str())
        .is_some_and(|stem| {
            if stem.is_ascii() {
                stem.eq_ignore_ascii_case(term)
            } else {
                stem.to_lowercase() == term
            }
        })
}

fn field_weight(field: DocumentField) -> f64 {
    match field {
        DocumentField::FileName => 2.4,
        DocumentField::RelativePath => 0.4,
        DocumentField::Extension => 0.05,
        DocumentField::Content => 1.0,
        DocumentField::Identifier => 0.15,
        DocumentField::Symbol => 0.70,
        DocumentField::Import => 0.05,
        DocumentField::Comment => 0.24,
        DocumentField::StringLiteral => 0.1,
        DocumentField::Frontmatter => 0.25,
    }
}

fn saturation(tf: usize, length: usize, average: f64) -> f64 {
    let frequency = tf as f64;
    2.6 * frequency / (frequency + 1.6 * (0.82 + 0.18 * length as f64 / average))
}

fn field_impact(field: DocumentField, tf: usize, length: usize, average: f64) -> f64 {
    let value = match field {
        DocumentField::FileName | DocumentField::RelativePath | DocumentField::Extension => 1.0,
        _ => saturation(tf, length, average),
    };
    field_weight(field) * value
}

// Inline in the posting loop so the compiler can reuse scoring constants.
#[inline(always)]
fn impact(posting: &TermDocument, average: f64) -> f64 {
    if !posting.is_fielded() {
        return saturation(posting.term_freq, posting.length, average);
    }
    posting
        .matched_fields()
        .map(|(field, tf, _)| field_impact(field, tf, posting.length, average))
        .sum()
}

// Several fields may describe the same occurrence. Diminishing returns
// reward covering distinct terms while retaining the stronger field signals.
fn evidence_scale(total: f64, broad: bool) -> f64 {
    if broad {
        0.20 + 0.80 * 2.6 / (1.6 + total)
    } else {
        1.0
    }
}

#[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.rank.code", level = "info", skip_all, fields(terms = query.len())))]
pub(crate) fn candidates<'a>(
    index: &'a impl RankedIndexReader,
    query: &AnalyzedQuery,
) -> Vec<Candidate<'a>> {
    let plan = Plan::new(index, query);
    let longest = plan.terms.iter().map(|t| t.df).max().unwrap_or(0);
    let mut scores = ScoreAccumulator::with_hint(index.num_docs(), longest);
    let mut named = Vec::new();
    for evidence in &plan.terms {
        let Some(postings) = index.postings(evidence.term) else {
            continue;
        };
        let weight = evidence.weight * evidence.idf;
        for (id, posting) in postings.iter() {
            let total = impact(posting, plan.average);
            scores.add(id, weight * evidence_scale(total, plan.broad) * total);
            if evidence.heading
                && posting.in_file_name()
                && index
                    .document(id)
                    .is_some_and(|doc| matches_stem(doc, &evidence.term.0))
            {
                named.push(id);
            }
        }
    }
    // One normalized stem per file, one posting per (term, document).
    // Apply the multiplier once after all of this file's terms contribute.
    for id in named {
        scores.multiply(id, STEM_BOOST);
    }
    scores
        .into_iter()
        .filter_map(|(id, raw)| {
            let metadata = index.document(id)?;
            Some(Candidate {
                metadata,
                score: raw * plan.names.context_weight(metadata),
            })
        })
        .collect()
}

pub(crate) fn explain(
    index: &impl RankedIndexReader,
    plan: &Plan<'_>,
    id: DocId,
) -> Vec<TermExplanation> {
    let Some(doc) = index.document(id) else {
        return Vec::new();
    };
    let named = doc
        .path
        .file_stem()
        .and_then(|s| s.to_str())
        .is_some_and(|stem| {
            let name = stem.to_lowercase();
            plan.terms.iter().any(|ev| {
                ev.heading
                    && ev.term.0 == name
                    && index
                        .postings(ev.term)
                        .is_some_and(|list| list.get(id).is_some_and(TermDocument::in_file_name))
            })
        });
    let context = plan.names.context_weight(doc) * if named { STEM_BOOST } else { 1.0 };
    plan.terms
        .iter()
        .filter_map(|ev| {
            let list = index.postings(ev.term)?;
            let posting = list.get(id)?;
            let total = impact(posting, plan.average);
            let scale = ev.weight * ev.idf * context * evidence_scale(total, plan.broad);
            let matched_fields = posting
                .matched_fields()
                .map(|(field, tf, length)| FieldContribution {
                    field,
                    term_frequency: tf,
                    field_length: length,
                    field_weight: field_weight(field),
                    contribution: scale * field_impact(field, tf, posting.length, plan.average),
                })
                .collect();
            Some(TermExplanation {
                term: ev.term.0.clone(),
                provenance: ev.provenance.as_str().to_owned(),
                query_weight: ev.weight,
                term_frequency: posting.term_freq,
                document_frequency: ev.df,
                idf: ev.idf,
                matched_fields,
                contribution: scale * total,
            })
        })
        .collect()
}

pub(crate) fn phrase_config(query: &AnalyzedQuery) -> Option<crate::ProximityConfig> {
    // Full issue descriptions frequently contain unrelated strings in logs or examples.
    (!query.original_text().contains('\n') && !query.phrases().is_empty()).then_some(
        crate::ProximityConfig {
            window: 0,
            phrase_boost: 2.0,
            proximity_boost: 0.0,
        },
    )
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    quickcheck::quickcheck! {
        fn score_is_monotone_and_bounded(a: u16, b: u16, len: u32, avg: u32) -> bool {
            let score = |freq| saturation(freq, len as usize, f64::from(avg.max(1)));
            let low = score(usize::from(a.min(b)));
            let high = score(usize::from(a.max(b)));
            low >= 0.0 && low <= high && high <= 2.6 + f64::EPSILON
                && evidence_scale(low, true)*low <= evidence_scale(high, true)*high + 1e-12
        }
    }

    #[test]
    fn path_mentions_respect_component_boundaries() {
        use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
        let names = Names::parse("error at src/example.f90:19");
        let mut docs = DocumentRegistry::new();
        let exact = docs.insert_or_update(Path::new("lib/src/example.f90").into(), 0, 0);
        let suffix = docs.insert_or_update(Path::new("lib/notsrc/example.f90").into(), 0, 0);
        let other = docs.insert_or_update(Path::new("lib/src/other.f90").into(), 0, 0);
        let weight = |id| names.context_weight(docs.get(id).unwrap());
        assert!(weight(exact) > weight(suffix));
        assert!(weight(suffix) > weight(other));
    }

    #[test]
    fn incidental_trace_does_not_disable_role_but_explicit_paths_do() {
        use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
        let mut docs = DocumentRegistry::new();
        let id = docs.insert_or_update(Path::new("tests/check.odd").into(), 0, 0);
        let mut doc = docs.get(id).unwrap().clone();
        doc.quality_signals.test = true;
        let score = |query: &str| Names::parse(query).context_weight(&doc);
        assert!(score("worker stopped\n/home/build/tests/check.odd:33") < 1.0);
        assert!(score("worker stopped\n/home/build/tests/check.odd:33") > score("worker stopped"));
        assert!(score(r"C:\checkout\tests\check.odd:40") > score("contest/check.odd:40"));
        assert!(score("tests/check.odd") > 1.0);
        assert!(score("tests for worker\ntests/check.odd:33") > 1.0);
    }

    #[test]
    fn file_and_passage_weights_preserve_incidental_evidence() {
        let names = Names::parse("fix `alpha` beta\ngamma");
        let info = QueryTerm {
            frequency: 1,
            weight: 1.0,
            provenance: QueryTermProvenance::Original,
        };
        let weight = |term, weights| names.importance(term, &info, weights);
        assert!(weight("alpha", FILE) > weight("alpha", PASSAGE));
        assert!(weight("beta", FILE) > weight("gamma", PASSAGE));
        assert!(weight("gamma", PASSAGE) > weight("gamma", FILE));
        assert!(weight("gamma", FILE) > 0.0);
    }
}
