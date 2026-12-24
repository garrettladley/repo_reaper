//! A compound name competes with its components and a quoted fragment
//! with individual words anywhere in a file. Count complete evidence once.

use super::{
    AnalyzedQuery, DocumentField, Evidence, Plan, QueryTermProvenance, SATURATION, TermDocument,
    normalized_eq,
};

impl Evidence<'_> {
    #[inline]
    pub(super) fn name_credit(&self, posting: &TermDocument) -> f64 {
        if self.whole_name > 0.0 && posting.field_term_freq(DocumentField::Content) > 0 {
            self.whole_name
        } else {
            0.0
        }
    }
}

impl Plan<'_> {
    // One saturated content field and one filename match per original term.
    fn literal_budget(&self) -> f64 {
        let mass = self
            .terms
            .iter()
            .filter(|ev| ev.provenance == QueryTermProvenance::Original)
            .map(|ev| ev.weight * ev.idf)
            .sum::<f64>();
        mass * (SATURATION + self.fields.field_weight(DocumentField::FileName))
    }

    pub(super) fn recognize_literal(&mut self, query: &AnalyzedQuery) {
        if self.names.has_body() {
            return;
        }
        let text = query.original_text().trim();
        if let [phrase] = query.phrases()
            && text.strip_prefix('"').and_then(|s| s.strip_suffix('"')) == Some(phrase.raw.as_str())
        {
            self.whole_phrase = self.literal_budget();
            return;
        }
        if query.len() < 2 || self.names.exact.len() != 1 || !query.phrases().is_empty() {
            return;
        }
        let mut original = query
            .terms()
            .filter(|(_, info)| info.provenance == QueryTermProvenance::Original);
        if original.nth(1).is_none() {
            return;
        }
        if let Some(i) = self.terms.iter().position(|ev| {
            ev.provenance == QueryTermProvenance::Original
                && self.names.exact.contains_key(&ev.term.0)
                && normalized_eq(text, &ev.term.0)
        }) {
            self.terms[i].whole_name = self.literal_budget();
        }
    }

    pub(crate) fn phrase_bonus(&self, positional: f64) -> f64 {
        if positional > 0.0 {
            positional.min(super::PHRASE_BOOST * super::PHRASE_LIMIT as f64) + self.whole_phrase
        } else {
            0.0
        }
    }
}
