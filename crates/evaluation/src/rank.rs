use repo_reaper_one_indexed::OneIndexed;

/// Position in a ranked result list or a judge's order of preference.
/// Smaller ranks come first. Equal ranks express a tie.
///
/// ```
/// use repo_reaper_evaluation::Rank;
///
/// let second: Rank = serde_json::from_str("2")?;
/// assert!(Rank::FIRST < second);
/// assert_eq!(serde_json::to_string(&second)?, "2");
/// # Ok::<(), serde_json::Error>(())
/// ```
///
/// A source line cannot stand in for a rank.
///
/// ```compile_fail
/// use repo_reaper_evaluation::dataset::{EvidenceSpan, Relevance};
///
/// fn judge(span: &EvidenceSpan) -> Relevance {
///     Relevance::Relevant(span.start_line)
/// }
/// ```
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(transparent)]
pub struct Rank(OneIndexed);

impl Rank {
    /// The best rank.
    pub const FIRST: Self = Self(OneIndexed::MIN);

    /// Accept a one-based rank, rejecting zero.
    ///
    /// ```
    /// use repo_reaper_evaluation::Rank;
    ///
    /// assert_eq!(Rank::new(0), None);
    /// assert_eq!(Rank::new(1), Some(Rank::FIRST));
    /// ```
    pub const fn new(value: usize) -> Option<Self> {
        match OneIndexed::new(value) {
            Some(position) => Some(Self(position)),
            None => None,
        }
    }

    /// Convert a result's zero-based index to its rank.
    ///
    /// # Panics
    ///
    /// Panics if `index` is `usize::MAX`.
    ///
    /// ```
    /// use repo_reaper_evaluation::Rank;
    ///
    /// assert_eq!(Rank::from_zero_indexed(0), Rank::FIRST);
    /// assert_eq!(Rank::from_zero_indexed(1).get(), 2);
    /// ```
    #[track_caller]
    pub const fn from_zero_indexed(index: usize) -> Self {
        Self(OneIndexed::from_zero_indexed(index))
    }

    /// Return the one-based rank as an integer.
    ///
    /// ```
    /// use repo_reaper_evaluation::Rank;
    ///
    /// assert_eq!(Rank::FIRST.get(), 1);
    /// ```
    pub const fn get(self) -> usize {
        self.0.get()
    }
}
