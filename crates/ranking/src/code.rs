//! Field evidence for code navigation, including long issue descriptions.

mod literal;
mod phrase;

use repo_reaper_documents::{DocumentMetadata, DocumentRole};
use repo_reaper_position_kernel::{Cursor, REGION_GAP, minimum_span};
use repo_reaper_postings::{PostingList, TermDocument};
use repo_reaper_query::{AnalyzedQuery, CodeHints, Mention, QueryTerm, QueryTermProvenance};
use repo_reaper_reader::{RankedIndexReader, idf};
use repo_reaper_search_kernel::{CodeWeights, code_weights};
use repo_reaper_types::{DocId, DocumentField, Term};

use crate::{FieldContribution, ScoreAccumulator, TermExplanation, selection::Candidate};

/// Most query terms that code ranking and [`passage_terms`] use. Longer queries keep their strongest
/// terms.
pub const MAX_TERMS: usize = repo_reaper_search_kernel::MAX_PASSAGE_TERMS;

#[derive(Clone, Copy)]
struct Weights {
    body: f64,
    quoted: f64,
    component: f64,
    identifier: f64,
    file: bool,
}

// A title and its named symbols distinguish files. Within a file,
// reproduction details in the body help distinguish nearby occurrences.
const FILE: Weights = Weights {
    body: 0.10,
    quoted: 2.50,
    component: 1.5,
    identifier: 1.9,
    file: true,
};
const PASSAGE: Weights = Weights {
    body: 0.16,
    quoted: 1.55,
    component: 1.0,
    identifier: 1.9,
    file: false,
};

/// Returns the query terms to look for when picking a passage within a file, each with a weight.
///
/// Weights are 64 times a term's importance times its IDF, rounded and clamped to at least 1. Terms are
/// in ascending order. Those absent from the index are left out, and at most
/// [`MAX_PASSAGE_TERMS`](crate::MAX_PASSAGE_TERMS) remain.
///
/// Integer weights keep window updates exact and independent of summation order.
///
/// ```
/// # use std::{convert::Infallible, path::Path};
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_query::AnalyzedQuery;
/// # use repo_reaper_reader::IndexMode;
/// # use repo_reaper_tokenizer::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
/// # let build_index = |files: &[(&str, &str)], mode| {
/// #     let paths = files.iter().map(|(path, _)| path.into()).collect();
/// #     let read = |path: &Path| {
/// #         let file = files.iter().find(|(name, _)| Path::new(name) == path);
/// #         Ok::<_, Infallible>(file.unwrap().1.to_owned())
/// #     };
/// #     let Ok(index) = InvertedIndex::try_from_paths(paths, read, &config, mode, None);
/// #     index
/// # };
/// use repo_reaper_ranking::passage_terms;
///
/// let index = build_index(
///     &[("a.txt", "lock token"), ("b.txt", "lock"), ("c.txt", "lock")],
///     IndexMode::Lexical,
/// );
/// let query = AnalyzedQuery::new_code_search("token lock absent", &config);
/// let terms: Vec<_> = passage_terms(&index, &query).collect();
/// let [("lock", common), ("token", rare)] = terms[..] else {
///     panic!("unexpected terms: {terms:?}");
/// };
/// assert!(rare > common);
/// ```
pub fn passage_terms<'a>(
    index: &impl RankedIndexReader,
    query: &'a AnalyzedQuery,
) -> impl ExactSizeIterator<Item = (&'a str, u16)> {
    Plan::weighted_terms(index, query, PASSAGE)
        .into_iter()
        .map(|ev| {
            let weight = (ev.weight * ev.idf * 64.0)
                .round()
                .clamp(1.0, f64::from(u16::MAX));
            (ev.term.0.as_str(), weight as u16)
        })
}

fn importance(
    names: &CodeHints,
    term: &str,
    mention: Option<&Mention>,
    query_term: &QueryTerm,
    weights: Weights,
    idf: f64,
) -> f64 {
    if query_term.provenance != QueryTermProvenance::Original {
        return query_term.weight;
    }
    let mut weight = 1.0 + 0.30 * f64::from(query_term.frequency.min(10)).ln();
    let issue = names.has_body() && weights.file;
    let body = names.has_body() && !names.title.contains(term);
    if body {
        weight *= weights.body;
    }
    let quoted = names.quoted.contains(term);
    if quoted {
        weight *= weights.quoted;
        // Distinguish rare names in a reproduction from common quoted syntax.
        if body && issue {
            weight *= quote_factor(idf);
        }
    }
    match mention {
        Some(m) if m.symbol => {
            // A name confined to a single heading mention gets the same
            // credit as a component. Repeated names retain the full boost.
            weight *= if issue && m.in_title && query_term.frequency == 1 {
                weights.component
            } else {
                weights.identifier
            };
        }
        Some(m) if m.component => weight *= weights.component,
        None => weight *= 0.55,
        Some(_) => {}
    }
    if !quoted && (term.len() < 3 || term.bytes().all(|b| b.is_ascii_digit())) {
        weight *= 0.25;
    }
    if !term.chars().any(char::is_alphanumeric) {
        weight *= 0.05;
    }
    weight * (query_term.weight / f64::from(query_term.frequency))
}

fn quote_factor(idf: f64) -> f64 {
    (idf / 3.0).clamp(0.5, 2.0)
}

const MAX_ROLE: f64 = 1.15;
const QUALIFIED_PATH: f64 = 1.8;

// A path in the body multiplies the role. A path requested on its own
// replaces it. Include the possibility that the path misses entirely.
fn context_bound(names: &CodeHints) -> f64 {
    let role =
        if names.wants_tests || names.wants_config || names.wants_resources || names.wants_docs {
            MAX_ROLE
        } else {
            1.0
        };
    if names.paths.is_empty() {
        role
    } else if names.has_body() {
        role * QUALIFIED_PATH
    } else {
        QUALIFIED_PATH
    }
}

#[inline(always)]
fn context_weight(names: &CodeHints, metadata: &DocumentMetadata) -> f64 {
    let base = role_weight(names, metadata);
    if names.paths.is_empty() {
        return base;
    }
    path_weight(names, &metadata.path, base)
}

fn path_weight(names: &CodeHints, path: &std::path::Path, base: f64) -> f64 {
    let Some(references) = path_references(names, path) else {
        return base;
    };
    let qualified = references.iter().any(|reference| {
        reference.contains('/')
            && (path.ends_with(reference)
                || (path.components().nth(1).is_some()
                    && std::path::Path::new(reference).ends_with(path)))
    });
    let boost = if qualified { QUALIFIED_PATH } else { 1.15 };
    if names.has_body() {
        base * boost
    } else {
        boost
    }
}

fn path_references<'a>(names: &'a CodeHints, path: &std::path::Path) -> Option<&'a [String]> {
    // Most file hints in a trace miss. Check short lists without parsing
    // the path or hashing its last component. A slash or a dot at the end
    // may be discarded by Path, so leave those to the general case.
    let raw = path.as_os_str().as_encoded_bytes();
    if names.paths.len() <= 4 && !matches!(raw.last(), Some(b'/' | b'\\' | b'.')) {
        return names.paths.iter().find_map(|(file, refs)| {
            (raw.ends_with(file.as_bytes()) && path.file_name() == Some(file.as_ref()))
                .then_some(refs.as_slice())
        });
    }
    names
        .paths
        .get(path.file_name()?.to_str()?)
        .map(Vec::as_slice)
}

#[inline]
fn role_weight(names: &CodeHints, metadata: &DocumentMetadata) -> f64 {
    let flags = &metadata.quality_signals;
    if flags.generated || flags.vendor {
        return 0.25;
    }
    if flags.test {
        return if names.wants_tests { MAX_ROLE } else { 0.30 };
    }
    match flags.role {
        DocumentRole::History => return if names.wants_docs { 1.0 } else { 0.18 },
        DocumentRole::Documentation => return if names.wants_docs { MAX_ROLE } else { 0.30 },
        DocumentRole::Example => return 0.55,
        DocumentRole::Resource => return if names.wants_resources { 1.1 } else { 0.18 },
        DocumentRole::Source => {}
    }
    if flags.config_or_manifest {
        return if names.wants_config { 1.05 } else { 0.55 };
    }
    1.0
}

struct Evidence<'a> {
    term: &'a Term,
    provenance: QueryTermProvenance,
    heading: bool,
    anchor: bool,
    df: usize,
    idf: f64,
    weight: f64,
    whole_name: f64,
}

pub(crate) struct Plan<'a> {
    names: &'a CodeHints,
    terms: Vec<Evidence<'a>>,
    average: f64,
    fields: FieldWeights,
    opening: bool,
    broad: bool,
    whole_phrase: f64,
}

impl<'a> Plan<'a> {
    pub(crate) fn new(index: &impl RankedIndexReader, query: &'a AnalyzedQuery) -> Self {
        let names = query.code_hints();
        let structured = !names.paths.is_empty()
            || !names.quoted.is_empty()
            || !query.phrases().is_empty()
            || query.intent() == repo_reaper_query::QueryIntent::Path;
        let profile = code_weights(
            names.exact.len(),
            names.has_body(),
            structured,
            names.declaration,
        );
        let weights = Weights {
            identifier: f64::from(profile.identifier) / 100.0,
            ..FILE
        };
        let broad = !names.has_body()
            && names.exact.len() >= 4
            && names.quoted.is_empty()
            && !names.named_symbol
            && query.intent() == repo_reaper_query::QueryIntent::NaturalLanguage;
        let mut plan = Self {
            names,
            terms: Self::weighted_terms(index, query, weights),
            average: index.avg_doc_length().max(1.0),
            fields: FieldWeights::from(profile),
            opening: names.has_body() && query.allows_implicit_proximity(),
            broad,
            whole_phrase: 0.0,
        };
        // Supplied windows have already been selected around literal hits.
        if !plan.terms.is_empty() && query.allows_implicit_proximity() {
            plan.recognize_literal(query);
        }
        plan
    }

    fn weighted_terms(
        index: &impl RankedIndexReader,
        query: &'a AnalyzedQuery,
        weights: Weights,
    ) -> Vec<Evidence<'a>> {
        let names = query.code_hints();
        // In a short list of keywords no single filename represents the
        // whole request. Use a heading for prose, issues and inline code.
        let use_heading = names.has_body() || names.exact.len() >= 4 || !names.quoted.is_empty();
        let mut terms = query
            .terms()
            .filter_map(|(term, info)| {
                let df = index.doc_freq(term);
                if df == 0 {
                    return None;
                }
                let mention = names.exact.get(&term.0);
                let idf = idf(index.num_docs(), df).clamp(0.10, 7.0);
                Some(Evidence {
                    term,
                    provenance: info.provenance,
                    heading: use_heading && mention.is_some_and(|m| m.in_title),
                    anchor: query.allows_implicit_proximity()
                        && mention.is_some_and(|m| m.anchor)
                        && info.provenance == QueryTermProvenance::Original,
                    df,
                    idf,
                    weight: importance(names, &term.0, mention, info, weights, idf),
                    whole_name: 0.0,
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
        terms
    }

    /// Start with the shorter list. Cap the number of documents that
    /// need positional checks even for a pair of very common words.
    fn anchors<'i, I: RankedIndexReader>(
        &self,
        index: &'i I,
    ) -> Option<(I::Postings<'i>, I::Postings<'i>)> {
        if self.names.exact.len() < 2 {
            return None;
        }
        let (mut left, mut right) = strongest_pair(&self.terms)?;
        if left.df > right.df {
            std::mem::swap(&mut left, &mut right);
        }
        if left.df > (index.num_docs() / 8).max(1) {
            return None;
        }
        Some((index.postings(left.term)?, index.postings(right.term)?))
    }

    pub(crate) fn local_bonus(&self, index: &impl RankedIndexReader, id: DocId) -> Option<f64> {
        let (a, b) = self.anchors(index)?;
        nearby(a.get(id)?, b.get(id)?)
    }
}

/// The query plan is in term order. Prefer earlier terms on equal weight.
fn strongest_pair<'a, 'q>(
    terms: &'a [Evidence<'q>],
) -> Option<(&'a Evidence<'q>, &'a Evidence<'q>)> {
    let (mut first, mut second) = (None, None);
    let (mut best, mut runner_up) = (0.0, 0.0);
    for item in terms.iter().filter(|ev| ev.anchor) {
        let strength = item.weight * item.idf;
        if strength > best {
            (second, runner_up) = (first, best);
            (first, best) = (Some(item), strength);
        } else if strength > runner_up {
            (second, runner_up) = (Some(item), strength);
        }
    }
    Some((first?, second?))
}

fn nearby(left: &TermDocument, right: &TermDocument) -> Option<f64> {
    let a = left.field_positions(DocumentField::Content)?;
    let b = right.field_positions(DocumentField::Content)?;
    let width = minimum_span(&mut [Cursor::from_slice(a), Cursor::from_slice(b)])?;
    (width <= REGION_GAP).then(|| 4.0 / (16.0 + f64::from(width)))
}

const STEM_BOOST: f64 = 4.0 / 3.0;

fn matches_stem(doc: &DocumentMetadata, term: &str) -> bool {
    doc.path
        .file_stem()
        .and_then(|s| s.to_str())
        .is_some_and(|stem| normalized_eq(stem, term))
}

fn normalized_eq(text: &str, term: &str) -> bool {
    if text.is_ascii() {
        text.eq_ignore_ascii_case(term)
    } else {
        text.to_lowercase() == term
    }
}

struct FieldWeights {
    base: f64,
    length: f64,
    by_field: [f64; DocumentField::ALL.len()],
}

impl From<CodeWeights> for FieldWeights {
    fn from(weights: CodeWeights) -> Self {
        let mut by_field = [0.0; DocumentField::ALL.len()];
        for field in DocumentField::ALL {
            by_field[field as usize] = match field {
                DocumentField::FileName => 2.4,
                DocumentField::RelativePath => 0.4,
                DocumentField::Extension => 0.05,
                DocumentField::Content => 1.0,
                DocumentField::Identifier => 0.15,
                DocumentField::Symbol => f64::from(weights.declaration) / 100.0,
                DocumentField::Import => 0.05,
                DocumentField::Comment => 0.24,
                DocumentField::StringLiteral => 0.1,
                DocumentField::Frontmatter => 0.25,
            };
        }
        Self {
            base: f64::from(weights.base) / 100.0,
            length: f64::from(weights.length) / 100.0,
            by_field,
        }
    }
}

impl FieldWeights {
    fn field_weight(&self, field: DocumentField) -> f64 {
        self.by_field[field as usize]
    }

    fn length_norm(&self, length: usize, average: f64) -> f64 {
        1.6 * (self.base + self.length * length as f64 / average)
    }

    fn field_impact(&self, field: DocumentField, tf: usize, norm: f64) -> f64 {
        let value = match field {
            DocumentField::FileName | DocumentField::RelativePath | DocumentField::Extension => 1.0,
            _ => saturation(tf, norm),
        };
        self.field_weight(field) * value
    }

    // Inline in the posting loop so the compiler can reuse scoring constants.
    #[inline(always)]
    fn impact(&self, posting: &TermDocument, norm: f64) -> f64 {
        if !posting.is_fielded() {
            return saturation(posting.term_freq(), norm);
        }
        posting
            .matched_fields()
            .map(|(field, tf, _)| self.field_impact(field, tf, norm))
            .sum()
    }
}

const SATURATION: f64 = 2.6;
const PHRASE_BOOST: f64 = 2.0;
const PHRASE_LIMIT: usize = 2;

fn saturation(tf: usize, norm: f64) -> f64 {
    let frequency = tf as f64;
    SATURATION * frequency / (frequency + norm)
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

#[inline]
fn opening_credit(enabled: bool, posting: &TermDocument) -> f64 {
    if enabled && posting.in_opening_content() {
        0.25
    } else {
        0.0
    }
}

impl Plan<'_> {
    #[inline(always)]
    fn contribution(&self, posting: &TermDocument, weight: f64, opening: bool) -> f64 {
        let norm = self.fields.length_norm(posting.length(), self.average);
        let credit = opening_credit(opening, posting);
        let total = self.fields.impact(posting, norm) + credit;
        weight * evidence_scale(total, self.broad) * total
    }
}

// Choose this once per request. Short queries can skip the opening
// flag and extra addition in the innermost loop.
fn accumulate<const OPENING: bool>(
    index: &impl RankedIndexReader,
    plan: &Plan<'_>,
) -> ScoreAccumulator {
    let longest = plan.terms.iter().map(|t| t.df).max().unwrap_or(0);
    let mut scores = ScoreAccumulator::with_hint(index.num_docs(), longest);
    let mut named = Vec::new();
    for evidence in &plan.terms {
        let Some(postings) = index.postings(evidence.term) else {
            continue;
        };
        let weight = evidence.weight * evidence.idf;
        for (id, posting) in postings.iter() {
            scores.add(id, plan.contribution(posting, weight, OPENING));
            if evidence.heading
                && posting.in_file_name()
                && index
                    .document(id)
                    .is_some_and(|doc| matches_stem(doc, &evidence.term.0))
            {
                named.push(id);
            }
        }
        // Only the complete name pays for checking content membership.
        if evidence.whole_name > 0.0 {
            for (id, posting) in postings.iter() {
                let credit = evidence.name_credit(posting);
                if credit > 0.0 {
                    scores.add(id, credit);
                }
            }
        }
    }
    // One normalized stem per file, one posting per (term, document).
    // Apply the multiplier once after all of this file's terms contribute.
    for id in named {
        scores.multiply(id, STEM_BOOST);
    }
    scores
}

#[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.rank.code", level = "info", skip_all, fields(terms = query.len())))]
pub(crate) fn candidates<'a>(
    index: &'a impl RankedIndexReader,
    query: &AnalyzedQuery,
    top_n: Option<usize>,
) -> Vec<Candidate<'a>> {
    let plan = Plan::new(index, query);
    if plan.terms.is_empty() {
        return crate::selection::finish(Vec::new(), top_n);
    }
    // With one contribution per document there is nothing to merge.
    // Names, headings and phrases can update the same score again.
    if let [term] = plan.terms.as_slice()
        && !term.heading
        && term.whole_name == 0.0
        && phrase_config(query).is_none()
    {
        let weight = term.weight * term.idf;
        let mut rows = Vec::with_capacity(term.df);
        if let Some(postings) = index.postings(term.term) {
            for (id, posting) in postings.iter() {
                if let Some(metadata) = index.document(id) {
                    let raw = plan.contribution(posting, weight, plan.opening);
                    rows.push(Candidate {
                        metadata,
                        score: raw * context_weight(plan.names, metadata),
                    });
                }
            }
        }
        return crate::selection::finish(rows, top_n);
    }
    let mut scores = if plan.opening {
        accumulate::<true>(index, &plan)
    } else {
        accumulate::<false>(index, &plan)
    };
    let candidate = |(id, raw)| {
        let metadata = index.document(id)?;
        Some(Candidate {
            metadata,
            score: raw * context_weight(plan.names, metadata),
        })
    };
    if let Some(config) = phrase_config(query) {
        let (raw, slots) = scores.into_parts();
        let prepared = crate::proximity::prepare(index, query, &config);
        let hits = phrase::collect(&raw, &slots, &prepared);
        let factor = context_bound(plan.names);
        let bonuses: [_; PHRASE_LIMIT + 1] =
            std::array::from_fn(|n| plan.phrase_bonus(n as f64 * config.phrase_boost));
        return crate::selection::finish_by(
            raw.into_iter()
                .zip(hits)
                .map(|(row, n)| (row, bonuses[usize::from(n)])),
            top_n,
            |&((_, s), bonus)| {
                if s < 0.0 {
                    f64::INFINITY
                } else {
                    s * factor + bonus
                }
            },
            |(row, bonus)| {
                let mut result = candidate(row)?;
                result.score += bonus;
                Some(result)
            },
        );
    }
    if let Some((a, b)) = plan.anchors(index) {
        a.for_each_common(&b, |id, posting, other| {
            if let Some(extra) = nearby(posting, other) {
                scores.multiply(id, 1.0 + extra);
            }
        });
    }
    // For incidental paths we would have to allow both the role and the
    // qualified path boost. Resolve these rows in bulk before selection.
    if plan.names.has_body() && !plan.names.paths.is_empty() {
        return crate::selection::finish(scores.into_iter().filter_map(candidate).collect(), top_n);
    }
    let factor = context_bound(plan.names);
    crate::selection::finish_by(
        scores.into_iter(),
        top_n,
        |&(_, s)| if s < 0.0 { f64::INFINITY } else { s * factor },
        candidate,
    )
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
    let context = context_weight(plan.names, doc) * if named { STEM_BOOST } else { 1.0 };
    plan.terms
        .iter()
        .filter_map(|ev| {
            let list = index.postings(ev.term)?;
            let posting = list.get(id)?;
            let norm = plan.fields.length_norm(posting.length(), plan.average);
            let credit = opening_credit(plan.opening, posting);
            let total = plan.fields.impact(posting, norm) + credit;
            let scale = ev.weight * ev.idf * context * evidence_scale(total, plan.broad);
            let name = ev.name_credit(posting) * context;
            let matched_fields = posting
                .matched_fields()
                .map(|(field, tf, length)| {
                    let impact = plan.fields.field_impact(field, tf, norm);
                    let mut contribution = scale * impact;
                    if field == DocumentField::Content {
                        contribution = scale * (impact + credit) + name;
                    }
                    FieldContribution {
                        field,
                        term_frequency: tf,
                        field_length: length,
                        field_weight: plan.fields.field_weight(field),
                        contribution,
                    }
                })
                .collect();
            Some(TermExplanation {
                term: ev.term.0.clone(),
                provenance: ev.provenance.as_str().to_owned(),
                query_weight: ev.weight,
                term_frequency: posting.term_freq(),
                document_frequency: ev.df,
                idf: ev.idf,
                matched_fields,
                contribution: scale * total + name,
            })
        })
        .collect()
}

pub(crate) fn phrase_config(query: &AnalyzedQuery) -> Option<crate::ProximityConfig> {
    // Full issue descriptions frequently contain unrelated strings in logs or examples.
    (!query.phrases().is_empty()
        && !query.original_text().contains('\n')
        && !query.code_hints().has_body())
    .then_some(crate::ProximityConfig {
        window: 0,
        phrase_boost: PHRASE_BOOST,
        proximity_boost: 0.0,
    })
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    #[test]
    fn every_role_and_path_boost_fits_the_query_bound() {
        use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
        let mut docs = DocumentRegistry::new();
        let id = docs.insert_or_update(Path::new("lib/core.z").into(), 0, 0);
        let mut doc = docs.get(id).unwrap().clone();
        for request in ["", "core.z", "lib/core.z", "miss/core.z", "other.z"] {
            for bits in 0_u16..512 {
                let mut hints = CodeHints::parse(request);
                hints.multiline = bits & 1 != 0;
                hints.wants_tests = bits & 2 != 0;
                hints.wants_docs = bits & 4 != 0;
                hints.wants_resources = bits & 8 != 0;
                hints.wants_config = bits & 16 != 0;
                doc.quality_signals.generated = bits & 32 != 0;
                doc.quality_signals.vendor = bits & 64 != 0;
                doc.quality_signals.test = bits & 128 != 0;
                doc.quality_signals.config_or_manifest = bits & 256 != 0;
                for role in [
                    DocumentRole::Source,
                    DocumentRole::Documentation,
                    DocumentRole::History,
                    DocumentRole::Example,
                    DocumentRole::Resource,
                ] {
                    doc.quality_signals.role = role;
                    let weight = context_weight(&hints, &doc);
                    assert!(weight > 0.0 && weight <= context_bound(&hints));
                }
            }
        }
    }

    quickcheck::quickcheck! {
        fn selective_ranking_matches_accumulation_and_sort(
            input: Vec<(u8, u8)>, variant: u8, k: u8
        ) -> bool {
            use repo_reaper_index::InvertedIndex;
            use std::collections::HashMap;
            let docs = input.iter().enumerate().map(|(i, &(a, b))| {
                let path = format!("lib/{i}/core.z");
                let terms = [("core", u32::from(a) + 1), ("speed", u32::from(b) + 1)];
                (path, terms)
            }).collect::<Vec<_>>();
            let data = docs.iter().map(|(p,t)| (p.as_str(), t.as_slice())).collect::<Vec<_>>();
            let index = InvertedIndex::from_documents(&data);
            let text = ["core", "core speed", "lib/0/core.z", "tests for speed\nlib/1/core.z",
                "speed\ncore", "core.z", "core_speed"][usize::from(variant) % 7];
            let mut terms = HashMap::from([(Term("core".into()), 1)]);
            if text.contains("speed") { terms.insert(Term("speed".into()), 1); }
            let query = AnalyzedQuery::from_frequencies(text, terms);
            let plan = Plan::new(&index, &query);
            let scores = if plan.opening {
                accumulate::<true>(&index, &plan)
            } else {
                accumulate::<false>(&index, &plan)
            };
            let mut expected = scores.into_iter().map(|(id, mut raw)| {
                let metadata = index.document(id).unwrap();
                if let Some(extra) = plan.local_bonus(&index, id) {raw *= 1.0 + extra;}
                Candidate { metadata, score: raw * context_weight(plan.names, metadata) }
            }).collect::<Vec<_>>();
            if candidates(&index, &query, None) != expected { return false; }
            for row in &mut expected { row.score += row.metadata.quality_signals.prior_score(); }
            expected.sort_unstable();
            [1, 3, 10, usize::from(k)].into_iter().all(|limit| {
                candidates(&index, &query, Some(limit)) == expected[..limit.min(expected.len())]
            })
        }

        fn short_hint_lists_match_native_basename_lookup(prefix: String, word: String, kind: u8) -> bool {
            let file = format!("{word}.ß");
            let mut hints = CodeHints::parse("file.ß src/afile.ß");
            for i in 0..kind % 6 {
                hints.paths.insert(format!("alt{i}.c"), vec![format!("lib/alt{i}.c")]);
            }
            hints.paths.insert(file.clone(), vec![file.clone()]);
            let tail = ["", "/", "/.", "/..", "\\", "\\.", "//.", "./"][usize::from(kind) % 8];
            let raw = format!("{prefix}/{file}{tail}");
            let path = Path::new(&raw);
            let expected = path.file_name().and_then(|s| s.to_str()).and_then(|s| hints.paths.get(s));
            path_references(&hints, path) == expected.map(Vec::as_slice)
        }

        fn rare_quotes_gain_bounded_weight(a: u16, b: u16) -> bool {
            let low = quote_factor(f64::from(a.min(b)) / 8192.0);
            let high = quote_factor(f64::from(a.max(b)) / 8192.0);
            0.5 <= low && low <= high && high <= 2.0
        }

        fn two_anchors_match_stable_sort(input: Vec<(bool, u8, u8)>) -> bool {
            let keys = (0..input.len()).map(|i| Term(i.to_string())).collect::<Vec<_>>();
            let terms = input.into_iter().zip(&keys).map(|((anchor,weight,idf),term)| Evidence {
                term, anchor, df:1, heading:false, provenance: QueryTermProvenance::Original,
                weight:f64::from(weight%8), idf:f64::from(idf%8), whole_name:0.0
            }).collect::<Vec<_>>();
            let mut sorted = terms.iter().filter(|ev| ev.anchor && ev.weight * ev.idf > 0.0).collect::<Vec<_>>();
            sorted.sort_by(|a,b| (b.weight*b.idf).total_cmp(&(a.weight*a.idf)));
            strongest_pair(&terms).map(|(a,b)| (a.term,b.term))
                == sorted.get(..2).map(|pair|(pair[0].term,pair[1].term))
        }

        fn score_is_monotone_and_bounded(a: u16, b: u16, len: u32, avg: u32) -> bool {
            let fields = FieldWeights::from(code_weights(1, false, false, false));
            let score = |freq| saturation(freq, fields.length_norm(len as usize, f64::from(avg.max(1))));
            let low = score(usize::from(a.min(b)));
            let high = score(usize::from(a.max(b)));
            low >= 0.0 && low <= high && high <= 2.6 + f64::EPSILON
                && evidence_scale(low, true)*low <= evidence_scale(high, true)*high + 1e-12
        }

        fn hoisted_norm_preserves_score_bits(tf: usize, len: usize, avg: u32) -> bool {
            let average = f64::from(avg.max(1)) / 3.0;
            let freq = tf as f64;
            let expected = 2.6 * freq / (freq + 1.6 * (0.82 + 0.18 * len as f64 / average));
            let fields = FieldWeights::from(code_weights(1, false, false, false));
            saturation(tf, fields.length_norm(len, average)).to_bits() == expected.to_bits()
        }

        fn list_norm_is_closer_to_the_average(len: u32, avg: u32) -> bool {
            let avg = f64::from(avg.max(1));
            let norm = |words| {
                FieldWeights::from(code_weights(words, false, false, false))
                    .length_norm(len as usize, avg)
            };
            let expected = (norm(1) + 3.2) / 3.0;
            norm(2) == norm(3) && (norm(2) - expected).abs() <= expected * 1e-12
        }
    }

    #[test]
    fn suffix_filter_still_checks_the_whole_name() {
        let hints = CodeHints::parse("src/demo.roc ci/設定.文");
        for path in ["demo.roc", "./demo.roc/", "a/demo.roc/.", "設定.文"] {
            assert!(path_references(&hints, Path::new(path)).is_some(), "{path}");
        }
        for path in ["notdemo.roc", "demo.roc/..", "DATA.ROC", "a/未設定.文"] {
            assert!(path_references(&hints, Path::new(path)).is_none(), "{path}");
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let path = |bytes| Path::new(std::ffi::OsStr::from_bytes(bytes));
            assert!(path_references(&hints, path(b"\xff/demo.roc")).is_some());
            assert!(path_references(&hints, path(b"\xffdemo.roc")).is_none());
        }
    }

    #[test]
    fn path_mentions_respect_component_boundaries() {
        use repo_reaper_documents::{DocumentCatalog, DocumentRegistry};
        let names = CodeHints::parse("error at src/example.f90:19");
        let mut docs = DocumentRegistry::new();
        let exact = docs.insert_or_update(Path::new("lib/src/example.f90").into(), 0, 0);
        let suffix = docs.insert_or_update(Path::new("lib/notsrc/example.f90").into(), 0, 0);
        let other = docs.insert_or_update(Path::new("lib/src/other.f90").into(), 0, 0);
        let weight = |id| context_weight(&names, docs.get(id).unwrap());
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
        let score = |query: &str| context_weight(&CodeHints::parse(query), &doc);
        assert!(score("worker stopped\n/home/build/tests/check.odd:33") < 1.0);
        assert!(score("worker stopped\n/home/build/tests/check.odd:33") > score("worker stopped"));
        assert!(score(r"C:\checkout\tests\check.odd:40") > score("contest/check.odd:40"));
        assert!(score("tests/check.odd") > 1.0);
        assert!(score("tests for worker\ntests/check.odd:33") > 1.0);
    }

    #[test]
    fn an_explicit_path_or_configuration_request_overrides_source_preference() {
        use repo_reaper_documents::{DocumentCatalog, DocumentRegistry, StaticQualitySignals};
        let mut docs = DocumentRegistry::new();
        for path in ["service.conf", "tool.cfg", ".buildrc", "release.config.z"] {
            let id = docs.insert_or_update(Path::new(path).into(), 0, 0);
            let mut doc = docs.get(id).unwrap().clone();
            doc.quality_signals = StaticQualitySignals::analyze(&doc.path, "", 0);
            let score = |q| context_weight(&CodeHints::parse(q), &doc);
            assert!(score("worker retries") < 1.0);
            assert!(score("configure worker retries") > 1.0);
            assert!(score(path) > 1.0);
        }
    }

    #[test]
    fn quoted_body_names_use_corpus_rarity_only_for_file_ranking() {
        let names = CodeHints::parse("newClient fails\ncall `getToken` on an expired session");
        let score = |term: &str, frequency, weights, idf| {
            let query = QueryTerm {
                frequency,
                weight: f64::from(frequency),
                provenance: QueryTermProvenance::Original,
            };
            importance(&names, term, names.exact.get(term), &query, weights, idf)
        };
        let pivot = score("gettoken", 1, FILE, 3.0);
        assert_eq!(score("gettoken", 1, FILE, 0.1), pivot * 0.5);
        assert_eq!(score("gettoken", 1, FILE, 7.0), pivot * 2.0);
        assert_eq!(
            score("gettoken", 1, PASSAGE, 0.1),
            score("gettoken", 1, PASSAGE, 7.0)
        );
        assert_eq!(score("newclient", 1, FILE, 3.0), FILE.component);
        assert_eq!(score("newclient", 1, PASSAGE, 3.0), PASSAGE.identifier);
        assert!(score("newclient", 2, FILE, 3.0) > FILE.identifier);
        assert_eq!(
            score("session", 1, FILE, 0.1),
            score("session", 1, FILE, 7.0)
        );
    }

    #[test]
    fn file_and_passage_weights_preserve_incidental_evidence() {
        let names = CodeHints::parse("fix `alpha` beta\ngamma");
        let info = QueryTerm {
            frequency: 1,
            weight: 1.0,
            provenance: QueryTermProvenance::Original,
        };
        let weight =
            |term, weights| importance(&names, term, names.exact.get(term), &info, weights, 3.0);
        assert!(weight("alpha", FILE) > weight("alpha", PASSAGE));
        assert!(weight("beta", FILE) > weight("gamma", PASSAGE));
        assert!(weight("gamma", PASSAGE) > weight("gamma", FILE));
        assert!(weight("gamma", FILE) > 0.0);
    }
}
