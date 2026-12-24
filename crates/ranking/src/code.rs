//! Field evidence for code navigation, including long issue descriptions.

use std::collections::{HashMap, HashSet};

use repo_reaper_documents::{DocumentMetadata, DocumentRole};
use repo_reaper_index::{PostingList, RankedIndexReader, TermDocument, idf};
use repo_reaper_query::{AnalyzedQuery, QueryTerm, QueryTermProvenance};
use repo_reaper_tokenizer::{lexemes, tokenize_identifier};
use repo_reaper_types::{DocId, DocumentField, Term};

use crate::{FieldContribution, ScoreAccumulator, TermExplanation, scorer::Candidate};

pub const MAX_TERMS: usize = 128;

/// Reuse the file ranker's evidence weights when localizing the query.
/// Integer weights keep window updates exact and independent of summation order.
pub fn passage_terms<'a>(
    index: &impl RankedIndexReader,
    query: &'a AnalyzedQuery,
) -> impl ExactSizeIterator<Item = (&'a str, u16)> {
    Plan::new(index, query).terms.into_iter().map(|ev| {
        let weight = (ev.weight * ev.idf * 64.0)
            .round()
            .clamp(1.0, f64::from(u16::MAX));
        (ev.term.0.as_str(), weight as u16)
    })
}

#[derive(Default)]
struct Names {
    title: HashSet<String>,
    exact: HashMap<String, bool>,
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
        let mut lines = text.lines().filter(|s| !s.trim().is_empty());
        let first = lines.next().unwrap_or(text);
        let mut names = Names {
            multiline: lines.next().is_some(),
            ..Names::default()
        };
        for word in lexemes(first) {
            let lower = word.to_ascii_lowercase();
            match lower.as_str() {
                "docs" | "documentation" | "readme" | "tutorial" | "changelog" => {
                    names.wants_docs = true
                }
                "translations" | "translation" | "locale" | "i18n" | "localization"
                | "lockfile" => names.wants_resources = true,
                "test" | "tests" | "spec" | "specs" | "fixtures" => names.wants_tests = true,
                "config" | "configuration" | "configure" | "settings" | "manifest" => {
                    names.wants_config = true
                }
                _ => {}
            }
            if names.multiline
                && let Some(tokens) = tokenize_identifier(word)
            {
                names.title.extend([tokens.exact, tokens.compound]);
                names.title.extend(tokens.parts);
            }
        }
        for word in lexemes(text) {
            let entry = names.exact.entry(word.to_ascii_lowercase()).or_default();
            let symbol = named_symbol(word);
            names.named_symbol |= symbol;
            *entry |= symbol
                || word
                    .as_bytes()
                    .windows(2)
                    .any(|w| w[0].is_ascii_alphabetic() && w[1].is_ascii_digit());
        }
        for quoted in text.split('`').skip(1).step_by(2).filter(|s| s.len() <= 96) {
            names
                .quoted
                .extend(lexemes(quoted).map(str::to_ascii_lowercase));
        }
        for reference in text
            .split(|c: char| {
                !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '/' | '\\' | '.'))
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

    fn importance(&self, term: &str, query_term: &QueryTerm) -> f64 {
        if query_term.provenance != QueryTermProvenance::Original {
            return query_term.weight;
        }
        let mut weight = 1.0 + 0.30 * f64::from(query_term.frequency.min(10)).ln();
        if self.multiline && !self.title.contains(term) {
            weight *= 0.16;
        }
        let quoted = self.quoted.contains(term);
        if quoted {
            weight *= 1.55;
        }
        match self.exact.get(term) {
            Some(true) => weight *= 1.9,
            None => weight *= 0.55,
            Some(false) => {}
        }
        if !quoted && (term.len() < 3 || term.bytes().all(|b| b.is_ascii_digit())) {
            weight *= 0.25;
        }
        if !term.bytes().any(|b| b.is_ascii_alphanumeric()) {
            weight *= 0.05;
        }
        weight * (query_term.weight / f64::from(query_term.frequency))
    }

    fn context_weight(&self, metadata: &DocumentMetadata) -> f64 {
        if !self.paths.is_empty()
            && let Some(name) = metadata.path.file_name().and_then(|s| s.to_str())
            && let Some(paths) = self.paths.get(name)
        {
            if paths
                .iter()
                .any(|p| p.contains('/') && metadata.path.ends_with(p))
            {
                return 1.8;
            }
            return 1.15;
        }
        let flags = &metadata.quality_signals;
        if flags.generated || flags.vendor {
            return 0.25;
        }
        if flags.test {
            return if self.wants_tests { 1.15 } else { 0.45 };
        }
        match flags.role {
            DocumentRole::History => return if self.wants_docs { 1.0 } else { 0.18 },
            DocumentRole::Documentation => return if self.wants_docs { 1.15 } else { 0.46 },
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
        let names = Names::parse(query.original_text());
        let broad = !names.multiline
            && names.exact.len() >= 4
            && names.quoted.is_empty()
            && !names.named_symbol
            && query.intent() == repo_reaper_query::QueryIntent::NaturalLanguage;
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
                    df,
                    idf: idf(index.num_docs(), df).clamp(0.10, 7.0),
                    weight: names.importance(&term.0, info),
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

fn field_weight(field: DocumentField) -> f64 {
    match field {
        DocumentField::FileName => 2.4,
        DocumentField::RelativePath => 0.25,
        DocumentField::Extension => 0.05,
        DocumentField::Content => 1.0,
        DocumentField::Identifier => 0.15,
        DocumentField::Symbol => 0.70,
        DocumentField::Import => 0.05,
        DocumentField::Comment => 0.16,
        DocumentField::StringLiteral => 0.23,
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
    for evidence in &plan.terms {
        let Some(postings) = index.postings(evidence.term) else {
            continue;
        };
        let weight = evidence.weight * evidence.idf;
        for (id, posting) in postings.iter() {
            let total = impact(posting, plan.average);
            scores.add(id, weight * evidence_scale(total, plan.broad) * total);
        }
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
    let context = plan.names.context_weight(doc);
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
}
