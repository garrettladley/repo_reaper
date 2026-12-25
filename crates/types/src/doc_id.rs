/// Number identifying one document within an index.
///
/// IDs mean nothing outside the index that assigned them. They order and hash
/// as their numeric value.
///
/// ```
/// use repo_reaper_types::DocId;
///
/// let mut ids = [DocId::from_u32(10), DocId::from_u32(9)];
/// ids.sort();
/// assert_eq!(ids.map(DocId::as_u32), [9, 10]);
/// ```
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub struct DocId(u32);

impl DocId {
    /// Wraps a raw ID. Every `u32` is accepted, and nothing checks that a document
    /// with this ID exists.
    ///
    /// ```
    /// use repo_reaper_types::DocId;
    ///
    /// let first = DocId::from_u32(0);
    /// assert_eq!(first.as_u32(), 0);
    /// assert!(first < DocId::from_u32(u32::MAX));
    /// ```
    pub fn from_u32(value: u32) -> Self {
        Self(value)
    }

    /// Returns the raw ID passed to [`DocId::from_u32`].
    ///
    /// ```
    /// use repo_reaper_types::DocId;
    ///
    /// assert_eq!(DocId::from_u32(42).as_u32(), 42);
    /// ```
    pub fn as_u32(self) -> u32 {
        self.0
    }
}
