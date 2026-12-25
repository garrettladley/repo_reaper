use std::{
    collections::BTreeMap,
    io::{BufRead, Write},
    path::PathBuf,
};

use repo_reaper_one_indexed::OneIndexed;
use repo_reaper_postings::PostingList;
use repo_reaper_query::{AnalyzedQuery, QueryTermProvenance};
use repo_reaper_ranking::{RankingAlgo, Score};
use repo_reaper_reader::RankedIndexReader;
use repo_reaper_types::DocumentField;

use crate::dataset::{EvaluationData, Relevance};

/// Ranking features of one retrieved document for one query.
///
/// See [`export_feature_rows`] for the feature names.
///
/// ```
/// use std::collections::BTreeMap;
/// use repo_reaper_evaluation::features::RankingFeatureRow;
/// use repo_reaper_one_indexed::OneIndexed;
///
/// let row = RankingFeatureRow {
///     query_id: "q1".into(),
///     query: "parser".into(),
///     query_intent: "Identifier".into(),
///     doc_path: "parser.rs".into(),
///     rank: OneIndexed::MIN,
///     relevance: None,
///     features: BTreeMap::from([("ranking_score".into(), 2.5)]),
///     expansion_provenance: BTreeMap::new(),
/// };
/// let json = serde_json::to_value(&row)?;
/// assert_eq!(json["rank"], 1);
/// assert_eq!(json["features"]["ranking_score"], 2.5);
/// assert!(json["relevance"].is_null());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct RankingFeatureRow {
    /// Groups the rows of one query: `q` and the 1-based position of the query
    /// in the dataset, when written by [`export_evaluation_features_to_sink`].
    pub query_id: String,
    /// Query text before analysis.
    pub query: String,
    /// Name of the detected [`QueryIntent`](repo_reaper_query::QueryIntent)
    /// variant, such as `NaturalLanguage`.
    pub query_intent: String,
    /// Retrieved file, relative to the index root.
    pub doc_path: PathBuf,
    /// Position in the ranking, 1 being the best score.
    pub rank: OneIndexed,
    /// Judged order of preference, 1 being best. `None` covers both files judged
    /// non-relevant and files never judged.
    pub relevance: Option<OneIndexed>,
    /// Feature values by name.
    pub features: BTreeMap<String, f64>,
    /// Query terms added by expansion, each mapped to `controlled_expansion` or
    /// `feedback`. Terms the user typed are left out.
    pub expansion_provenance: BTreeMap<String, String>,
}

/// Says that one document should rank above another for a query.
///
/// ```
/// use std::collections::BTreeMap;
/// use repo_reaper_evaluation::features::export_pairwise_preferences;
/// use repo_reaper_one_indexed::OneIndexed;
///
/// let ranks = BTreeMap::from([
///     ("a.rs".into(), OneIndexed::new(3).unwrap()),
///     ("b.rs".into(), OneIndexed::MIN),
/// ]);
/// let pair = &export_pairwise_preferences("q1", &ranks)[0];
/// assert_eq!(pair.preferred_doc.to_str(), Some("b.rs"));
/// assert!(pair.preferred_relevance < pair.dispreferred_relevance);
/// ```
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct PairwisePreferenceRow {
    /// Query the preference belongs to, as in [`RankingFeatureRow::query_id`].
    pub query_id: String,
    /// Document that should rank higher.
    pub preferred_doc: PathBuf,
    /// Document that should rank lower. It is still a relevant document.
    pub dispreferred_doc: PathBuf,
    /// Judged rank of the preferred document, always the smaller of the two.
    pub preferred_relevance: OneIndexed,
    /// Judged rank of the other document.
    pub dispreferred_relevance: OneIndexed,
}

/// One exported row, tagged in JSON by a `kind` field.
///
/// ```
/// use repo_reaper_evaluation::features::{FeatureExportRecord, PairwisePreferenceRow};
/// use repo_reaper_one_indexed::OneIndexed;
///
/// let record = FeatureExportRecord::PairwisePreference(PairwisePreferenceRow {
///     query_id: "q1".into(),
///     preferred_doc: "a.rs".into(),
///     dispreferred_doc: "b.rs".into(),
///     preferred_relevance: OneIndexed::MIN,
///     dispreferred_relevance: OneIndexed::new(2).unwrap(),
/// });
/// let json = serde_json::to_value(&record)?;
/// assert_eq!(json["kind"], "pairwise_preference");
/// assert_eq!(json["preferred_doc"], "a.rs");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FeatureExportRecord {
    /// Features of a retrieved document. Its `kind` is `feature`.
    Feature(RankingFeatureRow),
    /// Preference between two judged documents. Its `kind` is
    /// `pairwise_preference`.
    PairwisePreference(PairwisePreferenceRow),
}

/// Why feature records could not be written or read.
///
/// ```
/// use repo_reaper_evaluation::features::{
///     FeatureIoError, FeatureRecordSource, JsonlFeatureSource,
/// };
///
/// let result = JsonlFeatureSource::new("not json\n".as_bytes()).read_records();
/// assert!(matches!(result, Err(FeatureIoError::Json(_))));
/// ```
#[derive(Debug, thiserror::Error)]
pub enum FeatureIoError {
    /// Reading a line failed, or writing the newline after a record did.
    #[error("feature export I/O failed: {0}")]
    Io(#[from] std::io::Error),
    /// A line is not a valid record, or writing a record's JSON failed. The
    /// latter includes failures of the underlying writer.
    #[error("feature record JSON failed: {0}")]
    Json(#[from] serde_json::Error),
}

/// Destination for exported feature records.
///
/// ```
/// use std::convert::Infallible;
/// use repo_reaper_evaluation::features::{
///     FeatureExportRecord, FeatureRecordSink, PairwisePreferenceRow,
/// };
/// use repo_reaper_one_indexed::OneIndexed;
///
/// #[derive(Default)]
/// struct Collected(Vec<FeatureExportRecord>);
///
/// impl FeatureRecordSink for Collected {
///     type Error = Infallible;
///
///     fn write_record(&mut self, record: &FeatureExportRecord) -> Result<(), Infallible> {
///         self.0.push(record.clone());
///         Ok(())
///     }
/// }
///
/// let mut sink = Collected::default();
/// sink.write_record(&FeatureExportRecord::PairwisePreference(PairwisePreferenceRow {
///     query_id: "q1".into(),
///     preferred_doc: "a.rs".into(),
///     dispreferred_doc: "b.rs".into(),
///     preferred_relevance: OneIndexed::MIN,
///     dispreferred_relevance: OneIndexed::new(2).unwrap(),
/// }))?;
/// assert_eq!(sink.0.len(), 1);
/// # Ok::<(), Infallible>(())
/// ```
pub trait FeatureRecordSink {
    /// Failure to store a record.
    type Error;

    /// Stores one record. Export stops at the first error.
    ///
    /// ```
    /// use repo_reaper_evaluation::features::{
    ///     FeatureExportRecord, FeatureRecordSink, JsonlFeatureSink, PairwisePreferenceRow,
    /// };
    /// use repo_reaper_one_indexed::OneIndexed;
    ///
    /// let record = FeatureExportRecord::PairwisePreference(PairwisePreferenceRow {
    ///     query_id: "q1".into(),
    ///     preferred_doc: "a.rs".into(),
    ///     dispreferred_doc: "b.rs".into(),
    ///     preferred_relevance: OneIndexed::MIN,
    ///     dispreferred_relevance: OneIndexed::new(2).unwrap(),
    /// });
    /// let mut bytes = Vec::new();
    /// let mut sink = JsonlFeatureSink::new(&mut bytes);
    /// sink.write_record(&record)?;
    /// sink.write_record(&record)?;
    /// assert_eq!(String::from_utf8(bytes)?.lines().count(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn write_record(&mut self, record: &FeatureExportRecord) -> Result<(), Self::Error>;
}

/// Origin of stored feature records.
///
/// ```
/// use std::convert::Infallible;
/// use repo_reaper_evaluation::features::{FeatureExportRecord, FeatureRecordSource};
///
/// struct InMemory(Vec<FeatureExportRecord>);
///
/// impl FeatureRecordSource for InMemory {
///     type Error = Infallible;
///
///     fn read_records(&mut self) -> Result<Vec<FeatureExportRecord>, Infallible> {
///         Ok(std::mem::take(&mut self.0))
///     }
/// }
///
/// let record: FeatureExportRecord = serde_json::from_str(
///     r#"{"kind": "pairwise_preference", "query_id": "q1",
///         "preferred_doc": "a.rs", "dispreferred_doc": "b.rs",
///         "preferred_relevance": 1, "dispreferred_relevance": 2}"#,
/// )?;
/// assert_eq!(InMemory(vec![record]).read_records()?.len(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait FeatureRecordSource {
    /// Failure to read or decode the records.
    type Error;

    /// Reads all remaining records, in the order they were written.
    ///
    /// ```
    /// use repo_reaper_evaluation::features::{
    ///     FeatureExportRecord, FeatureRecordSource, JsonlFeatureSource,
    /// };
    ///
    /// let line = r#"{"kind": "pairwise_preference", "query_id": "q7", "preferred_doc": "a.rs", "dispreferred_doc": "b.rs", "preferred_relevance": 1, "dispreferred_relevance": 2}"#;
    /// let mut source = JsonlFeatureSource::new(line.as_bytes());
    ///
    /// let records = source.read_records()?;
    /// assert!(matches!(
    ///     &records[0],
    ///     FeatureExportRecord::PairwisePreference(row) if row.query_id == "q7"
    /// ));
    /// // Nothing is left for a second call.
    /// assert!(source.read_records()?.is_empty());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn read_records(&mut self) -> Result<Vec<FeatureExportRecord>, Self::Error>;
}

/// Writes each record as one line of JSON.
///
/// ```
/// use std::collections::BTreeMap;
/// use repo_reaper_evaluation::features::{
///     FeatureExportRecord, FeatureRecordSink, JsonlFeatureSink, export_pairwise_preferences,
/// };
/// use repo_reaper_one_indexed::OneIndexed;
///
/// let ranks = BTreeMap::from([
///     ("a.rs".into(), OneIndexed::MIN),
///     ("b.rs".into(), OneIndexed::new(2).unwrap()),
/// ]);
/// let mut bytes = Vec::new();
/// let mut sink = JsonlFeatureSink::new(&mut bytes);
/// for row in export_pairwise_preferences("q1", &ranks) {
///     sink.write_record(&FeatureExportRecord::PairwisePreference(row))?;
/// }
/// assert!(bytes.starts_with(br#"{"kind":"pairwise_preference","query_id":"q1""#));
/// assert!(bytes.ends_with(b"}\n"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct JsonlFeatureSink<W> {
    writer: W,
}

impl<W> JsonlFeatureSink<W>
where
    W: Write,
{
    /// Wraps `writer`. Each record makes several small writes, so buffer files.
    ///
    /// The sink never flushes. Pass `&mut writer` to keep hold of a buffered
    /// writer and flush it yourself.
    ///
    /// ```
    /// use std::io::{BufWriter, Write};
    /// use repo_reaper_evaluation::features::{
    ///     FeatureExportRecord, FeatureRecordSink, JsonlFeatureSink, PairwisePreferenceRow,
    /// };
    /// use repo_reaper_one_indexed::OneIndexed;
    ///
    /// let mut writer = BufWriter::new(Vec::new());
    /// let mut sink = JsonlFeatureSink::new(&mut writer);
    /// sink.write_record(&FeatureExportRecord::PairwisePreference(PairwisePreferenceRow {
    ///     query_id: "q1".into(),
    ///     preferred_doc: "a.rs".into(),
    ///     dispreferred_doc: "b.rs".into(),
    ///     preferred_relevance: OneIndexed::MIN,
    ///     dispreferred_relevance: OneIndexed::new(2).unwrap(),
    /// }))?;
    /// writer.flush()?;
    /// assert_eq!(writer.get_ref().last(), Some(&b'\n'));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(writer: W) -> Self {
        Self { writer }
    }
}

impl<W> FeatureRecordSink for JsonlFeatureSink<W>
where
    W: Write,
{
    type Error = FeatureIoError;

    fn write_record(&mut self, record: &FeatureExportRecord) -> Result<(), Self::Error> {
        serde_json::to_writer(&mut self.writer, record)?;
        self.writer.write_all(b"\n")?;
        Ok(())
    }
}

/// Reads records from lines of JSON, skipping blank lines.
///
/// The first bad line fails the whole read.
///
/// ```
/// use repo_reaper_evaluation::features::{FeatureRecordSource, JsonlFeatureSource};
///
/// let text = r#"
/// {"kind": "pairwise_preference", "query_id": "q1", "preferred_doc": "a.rs", "dispreferred_doc": "b.rs", "preferred_relevance": 1, "dispreferred_relevance": 2}
///
/// "#;
/// let records = JsonlFeatureSource::new(text.as_bytes()).read_records()?;
/// assert_eq!(records.len(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct JsonlFeatureSource<R> {
    reader: R,
}

impl<R> JsonlFeatureSource<R>
where
    R: BufRead,
{
    /// Wraps `reader`. Nothing is read until
    /// [`read_records`](FeatureRecordSource::read_records).
    ///
    /// ```
    /// use std::io::Cursor;
    /// use repo_reaper_evaluation::features::{FeatureRecordSource, JsonlFeatureSource};
    ///
    /// let mut source = JsonlFeatureSource::new(Cursor::new("\n\n"));
    /// assert!(source.read_records()?.is_empty());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(reader: R) -> Self {
        Self { reader }
    }
}

impl<R> FeatureRecordSource for JsonlFeatureSource<R>
where
    R: BufRead,
{
    type Error = FeatureIoError;

    fn read_records(&mut self) -> Result<Vec<FeatureExportRecord>, Self::Error> {
        self.reader
            .by_ref()
            .lines()
            .filter_map(|line| match line {
                Ok(line) if line.trim().is_empty() => None,
                other => Some(other),
            })
            .map(|line| {
                let line = line?;
                serde_json::from_str(&line).map_err(FeatureIoError::from)
            })
            .collect()
    }
}

/// Ranks every example and writes its feature rows, then its preference pairs.
///
/// Queries are numbered `q1`, `q2` and so on in dataset order. For each one, up
/// to `top_n` feature rows come first, best first. Preference pairs follow and
/// cover all relevant judgments, retrieved or not. Ranking uses no feedback
/// expansion. The first sink error is returned and leaves earlier records written.
///
/// ```
/// use repo_reaper_evaluation::{EvaluationData, RawEvaluationData};
/// use repo_reaper_evaluation::features::{JsonlFeatureSink, export_evaluation_features_to_sink};
/// use repo_reaper_ranking::RankingAlgo;
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_tokenizer::n_gram_transform;
/// # use repo_reaper_tokenizer::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
/// let dir = tempfile::tempdir()?;
/// std::fs::write(dir.path().join("parser.rs"), "parse parse")?;
/// std::fs::write(dir.path().join("lexer.rs"), "parse tokens")?;
/// let index = InvertedIndex::new(
///     dir.path(),
///     |text| n_gram_transform(text, &config),
///     Some(dir.path()),
/// );
/// let raw: RawEvaluationData = serde_json::from_str(
///     r#"{"local_root": ".", "examples": [{
///         "query": "parse", "narrative": "", "query_shape": "identifier",
///         "results": [
///             {"path": "parser.rs", "content": "", "relevant": true, "rank": 1},
///             {"path": "lexer.rs", "content": "", "relevant": true, "rank": 2}
///         ]
///     }]}"#,
/// )?;
/// let data = EvaluationData::parse(raw, &config)?;
///
/// let mut bytes = Vec::new();
/// let mut sink = JsonlFeatureSink::new(&mut bytes);
/// let ranking = RankingAlgo::BM25(Default::default());
/// export_evaluation_features_to_sink(&mut sink, &index, &ranking, &data, 10)?;
///
/// let text = String::from_utf8(bytes)?;
/// let kinds: Vec<_> = text.lines().map(|line| line.split('"').nth(3).unwrap()).collect();
/// assert_eq!(kinds, ["feature", "feature", "pairwise_preference"]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn export_evaluation_features_to_sink<S, I>(
    sink: &mut S,
    index: &I,
    ranking_algorithm: &RankingAlgo,
    evaluation_data: &EvaluationData,
    top_n: usize,
) -> Result<(), S::Error>
where
    S: FeatureRecordSink,
    I: RankedIndexReader + Sync,
{
    for (query_index, example) in evaluation_data.examples.iter().enumerate() {
        let query_id = format!("q{}", OneIndexed::from_zero_indexed(query_index));
        let relevance = example
            .results
            .iter()
            .filter_map(|result| match &result.relevance {
                Relevance::Relevant(rank) => Some((result.path.clone(), *rank)),
                Relevance::NonRelevant => None,
            })
            .collect::<BTreeMap<_, _>>();

        for row in export_feature_rows(
            index,
            ranking_algorithm,
            &query_id,
            &example.query,
            top_n,
            &relevance,
        ) {
            sink.write_record(&FeatureExportRecord::Feature(row))?;
        }

        for row in export_pairwise_preferences(&query_id, &relevance) {
            sink.write_record(&FeatureExportRecord::PairwisePreference(row))?;
        }
    }

    Ok(())
}

/// Ranks `query` and returns features of up to `top_n` documents, best first.
///
/// `relevance` maps relevant files to their judged rank and only fills
/// [`RankingFeatureRow::relevance`]. The result is empty when the query has no
/// terms, nothing matches, or `top_n` is 0.
///
/// Each row has these features. Flags are 0.0 or 1.0.
///
/// - `ranking_score`: score from `ranking_algorithm`. It is the only feature when
///   the index cannot look the document up.
/// - `static.*`: quality signals of the document, such as `static.file_depth`.
/// - `field_match.*`: occurrences of all query terms in one document field.
/// - `path_exact_contains_query`, `filename_exact_contains_query`: whether the
///   path or file name contains the trimmed query, ignoring ASCII case.
/// - `expansion.controlled_terms`, `expansion.feedback_terms`: number of query
///   terms added by each kind of expansion. The same for every row of a query.
/// - `regex.literal_evidence`: always 0.0.
///
/// ```
/// use std::collections::BTreeMap;
/// use repo_reaper_evaluation::features::export_feature_rows;
/// use repo_reaper_one_indexed::OneIndexed;
/// use repo_reaper_query::AnalyzedQuery;
/// use repo_reaper_ranking::RankingAlgo;
/// # use repo_reaper_index::InvertedIndex;
/// # use repo_reaper_tokenizer::n_gram_transform;
/// # use repo_reaper_tokenizer::Config;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: Default::default(),
/// # };
/// let dir = tempfile::tempdir()?;
/// std::fs::write(dir.path().join("parser.rs"), "parse parse")?;
/// std::fs::write(dir.path().join("lexer.rs"), "parse tokens")?;
/// let index = InvertedIndex::new(
///     dir.path(),
///     |text| n_gram_transform(text, &config),
///     Some(dir.path()),
/// );
///
/// let rows = export_feature_rows(
///     &index,
///     &RankingAlgo::BM25(Default::default()),
///     "q1",
///     &AnalyzedQuery::new("parse", &config),
///     10,
///     &BTreeMap::from([("parser.rs".into(), OneIndexed::MIN)]),
/// );
/// assert_eq!(rows[0].doc_path.to_str(), Some("parser.rs"));
/// assert_eq!(rows[0].rank, OneIndexed::MIN);
/// assert_eq!(rows[0].relevance, Some(OneIndexed::MIN));
/// assert_eq!(rows[0].features["path_exact_contains_query"], 1.0);
/// assert_eq!(rows[1].rank.get(), 2);
/// assert_eq!(rows[1].relevance, None);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn export_feature_rows<I>(
    index: &I,
    ranking_algorithm: &RankingAlgo,
    query_id: &str,
    query: &AnalyzedQuery,
    top_n: usize,
    relevance: &BTreeMap<PathBuf, OneIndexed>,
) -> Vec<RankingFeatureRow>
where
    I: RankedIndexReader + Sync,
{
    let ranked = ranking_algorithm
        .rank(index, query, top_n)
        .map(|scores| scores.0)
        .unwrap_or_default();

    ranked
        .iter()
        .enumerate()
        .map(|(rank, score)| RankingFeatureRow {
            query_id: query_id.to_string(),
            query: query.original_text().to_string(),
            query_intent: format!("{:?}", query.intent()),
            doc_path: score.doc_path.clone(),
            rank: OneIndexed::from_zero_indexed(rank),
            relevance: relevance.get(&score.doc_path).copied(),
            features: features_for_score(index, query, score),
            expansion_provenance: expansion_provenance(query),
        })
        .collect()
}

/// Returns one row for each pair of documents with different judged ranks.
///
/// The lower rank is preferred, and ties give no row. Rows are ordered by
/// preferred path, then by the other path. `n` documents with distinct ranks give
/// `n * (n - 1) / 2` rows.
///
/// ```
/// use std::collections::BTreeMap;
/// use repo_reaper_evaluation::features::export_pairwise_preferences;
/// use repo_reaper_one_indexed::OneIndexed;
///
/// let second = OneIndexed::new(2).unwrap();
/// let ranks = BTreeMap::from([
///     ("a.rs".into(), second),
///     ("b.rs".into(), OneIndexed::MIN),
///     ("c.rs".into(), second),
/// ]);
/// let rows = export_pairwise_preferences("q1", &ranks);
/// let pairs: Vec<_> = rows
///     .iter()
///     .map(|row| (row.preferred_doc.to_str().unwrap(), row.dispreferred_doc.to_str().unwrap()))
///     .collect();
/// assert_eq!(pairs, [("b.rs", "a.rs"), ("b.rs", "c.rs")]);
/// ```
pub fn export_pairwise_preferences(
    query_id: &str,
    relevance: &BTreeMap<PathBuf, OneIndexed>,
) -> Vec<PairwisePreferenceRow> {
    let judged = relevance.iter().collect::<Vec<_>>();
    let mut rows = Vec::new();

    for (preferred_doc, preferred_rank) in &judged {
        for (dispreferred_doc, dispreferred_rank) in &judged {
            if preferred_rank < dispreferred_rank {
                rows.push(PairwisePreferenceRow {
                    query_id: query_id.to_string(),
                    preferred_doc: (*preferred_doc).clone(),
                    dispreferred_doc: (*dispreferred_doc).clone(),
                    preferred_relevance: **preferred_rank,
                    dispreferred_relevance: **dispreferred_rank,
                });
            }
        }
    }

    rows
}

fn features_for_score<I>(index: &I, query: &AnalyzedQuery, score: &Score) -> BTreeMap<String, f64>
where
    I: RankedIndexReader + Sync,
{
    let mut features = BTreeMap::from([("ranking_score".to_string(), score.score)]);
    let Some(doc_id) = index.doc_id(&score.doc_path) else {
        return features;
    };
    let Some(metadata) = index.document(doc_id) else {
        return features;
    };

    for (name, value) in metadata.quality_signals.features() {
        features.insert(format!("static.{name}"), value);
    }

    for field in DocumentField::ALL {
        let count = query
            .terms()
            .filter_map(|(term, _)| {
                index.postings(term).and_then(|docs| {
                    docs.get(doc_id)
                        .map(|term_doc| term_doc.field_term_freq(field))
                })
            })
            .sum::<usize>();
        features.insert(format!("field_match.{}", field.as_str()), count as f64);
    }

    features.insert(
        "path_exact_contains_query".to_string(),
        contains_normalized(&score.doc_path.to_string_lossy(), query.original_text()),
    );
    features.insert(
        "filename_exact_contains_query".to_string(),
        score
            .doc_path
            .file_name()
            .and_then(|name| name.to_str())
            .map_or(0.0, |file_name| {
                contains_normalized(file_name, query.original_text())
            }),
    );
    features.insert(
        "expansion.controlled_terms".to_string(),
        provenance_count(query, QueryTermProvenance::ControlledExpansion) as f64,
    );
    features.insert(
        "expansion.feedback_terms".to_string(),
        provenance_count(query, QueryTermProvenance::Feedback) as f64,
    );
    features.insert("regex.literal_evidence".to_string(), 0.0);

    features
}

fn contains_normalized(haystack: &str, needle: &str) -> f64 {
    let haystack = haystack.to_ascii_lowercase();
    let needle = needle.trim().to_ascii_lowercase();
    if !needle.is_empty() && haystack.contains(&needle) {
        1.0
    } else {
        0.0
    }
}

fn provenance_count(query: &AnalyzedQuery, provenance: QueryTermProvenance) -> usize {
    query
        .terms()
        .filter(|(_, query_term)| query_term.provenance == provenance)
        .count()
}

fn expansion_provenance(query: &AnalyzedQuery) -> BTreeMap<String, String> {
    query
        .terms()
        .filter(|(_, query_term)| query_term.provenance != QueryTermProvenance::Original)
        .map(|(term, query_term)| (term.0.clone(), query_term.provenance.as_str().to_string()))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::{
        collections::BTreeMap,
        path::{Path, PathBuf},
    };

    use repo_reaper_index::InvertedIndex;
    use repo_reaper_one_indexed::OneIndexed;
    use repo_reaper_query::AnalyzedQuery;
    use repo_reaper_ranking::{BM25HyperParams, RankingAlgo};

    use super::{
        FeatureExportRecord, FeatureRecordSink, FeatureRecordSource, JsonlFeatureSink,
        JsonlFeatureSource, export_feature_rows, export_pairwise_preferences,
    };

    #[test]
    fn exports_inspectable_feature_rows() {
        let index = InvertedIndex::from_documents(&[("src/lib.rs", &[("rust", 2)])]);
        let query = AnalyzedQuery::from_frequencies(
            "rust",
            [(repo_reaper_types::Term("rust".to_string()), 1)].into(),
        );

        let rows = export_feature_rows(
            &index,
            &RankingAlgo::BM25(BM25HyperParams { k1: 1.2, b: 0.75 }),
            "q1",
            &query,
            1,
            &BTreeMap::new(),
        );

        assert_eq!(rows[0].query_id, "q1");
        assert!(rows[0].features.contains_key("ranking_score"));
        assert!(rows[0].features.contains_key("static.file_depth"));
    }

    #[test]
    fn exports_pairwise_preferences_from_graded_judgments() {
        let rows = export_pairwise_preferences(
            "q1",
            &BTreeMap::from([
                (PathBuf::from("a.rs"), OneIndexed::MIN),
                (PathBuf::from("b.rs"), OneIndexed::new(3).unwrap()),
                (PathBuf::from("c.rs"), OneIndexed::new(2).unwrap()),
            ]),
        );

        assert_eq!(rows.len(), 3);
        assert!(rows.iter().any(|row| row.preferred_doc == Path::new("a.rs")
            && row.dispreferred_doc == Path::new("b.rs")));
    }

    #[test]
    fn jsonl_sink_and_source_round_trip_feature_records() {
        let mut bytes = Vec::new();
        let record = FeatureExportRecord::PairwisePreference(super::PairwisePreferenceRow {
            query_id: "q1".to_string(),
            preferred_doc: PathBuf::from("a.rs"),
            dispreferred_doc: PathBuf::from("b.rs"),
            preferred_relevance: OneIndexed::MIN,
            dispreferred_relevance: OneIndexed::new(2).unwrap(),
        });

        JsonlFeatureSink::new(&mut bytes)
            .write_record(&record)
            .unwrap();
        let mut source = JsonlFeatureSource::new(std::io::Cursor::new(bytes));

        let records = source.read_records().unwrap();

        assert_eq!(records.len(), 1);
        assert!(matches!(
            &records[0],
            FeatureExportRecord::PairwisePreference(row)
                if row.preferred_doc == Path::new("a.rs")
        ));
    }
}
