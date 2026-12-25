/// One index key: a token as the tokenizer emitted it.
///
/// Comparison is exact and byte-wise. Building a `Term` does not lowercase or
/// split its text, so do that first. Maps keyed by `Term` accept `&str` lookups
/// without allocating.
///
/// ```
/// use std::collections::HashMap;
///
/// use repo_reaper_types::Term;
///
/// let frequencies = HashMap::from([(Term("bm25".to_string()), 3)]);
/// assert_eq!(frequencies.get("bm25"), Some(&3));
/// assert_eq!(frequencies.get("BM25"), None);
/// ```
#[derive(
    Hash, Eq, PartialEq, Ord, PartialOrd, Debug, Clone, serde::Serialize, serde::Deserialize,
)]
pub struct Term(
    /// The token text, stored as given.
    pub String,
);

impl std::borrow::Borrow<str> for Term {
    fn borrow(&self) -> &str {
        &self.0
    }
}
