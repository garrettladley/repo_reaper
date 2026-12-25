/// Returns a smoothed inverse document frequency: `ln((doc_count + 1) / (doc_freq + 0.5))`.
///
/// The rarer the term, the larger the weight. It stays above zero even for a term
/// in every document, and finite when `doc_freq` is zero. It is negative only if
/// `doc_freq` exceeds `doc_count`, which a consistent index never reports.
///
/// # Examples
///
/// ```
/// use repo_reaper_reader::idf;
///
/// // One of two documents: ln(3 / 1.5)
/// assert_eq!(idf(2, 1), 2.0_f64.ln());
///
/// assert!(idf(1000, 1) > idf(1000, 500));
/// assert!(idf(1000, 1000) > 0.0);
/// ```
pub fn idf(doc_count: usize, doc_freq: usize) -> f64 {
    ((doc_count as f64 + 1.0) / (doc_freq as f64 + 0.5)).ln()
}
