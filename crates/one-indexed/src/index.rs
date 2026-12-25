use core::num::NonZeroUsize;

#[cfg(verus_only)]
use vstd::prelude::*;

/// A position counted from one. Use [`Self::from_zero_indexed`] with
/// `enumerate()` and [`Self::new`] for positions read from input.
///
/// ```
/// use repo_reaper_one_indexed::OneIndexed;
///
/// let line = OneIndexed::from_zero_indexed(0);
/// assert_eq!(line, OneIndexed::MIN);
/// assert_eq!(line.get(), 1);
/// ```
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(transparent)
)]
pub struct OneIndexed(NonZeroUsize);

#[cfg(verus_only)]
verus! {
    impl OneIndexed {
        pub closed spec fn value(self) -> usize { self.0.get() }
    }
}

#[cfg(not(verus_only))]
impl OneIndexed {
    /// The first position.
    pub const MIN: Self = Self(NonZeroUsize::MIN);
    /// The largest representable position.
    pub const MAX: Self = Self(NonZeroUsize::MAX);
}

#[cfg_attr(verus_only, verus_verify)]
impl OneIndexed {
    /// Accept an existing one-based position, rejecting zero.
    ///
    /// ```
    /// use repo_reaper_one_indexed::OneIndexed;
    ///
    /// assert_eq!(OneIndexed::new(0), None);
    /// assert_eq!(OneIndexed::new(1), Some(OneIndexed::MIN));
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(out =>
        ensures out.is_some() == (value > 0), out matches Some(n) ==> n.value() == value,
    ))]
    pub const fn new(value: usize) -> Option<Self> {
        match NonZeroUsize::new(value) {
            Some(n) => Some(Self(n)),
            None => None,
        }
    }

    /// Convert a zero-based index to a one-based position.
    ///
    /// For untrusted indices, use `OneIndexed::MIN.checked_add(index)` to
    /// handle overflow explicitly.
    ///
    /// # Panics
    ///
    /// Panics for `usize::MAX`, the only index with no one-based representation.
    ///
    /// ```
    /// use repo_reaper_one_indexed::OneIndexed;
    ///
    /// assert_eq!(OneIndexed::from_zero_indexed(2).get(), 3);
    /// assert_eq!(OneIndexed::from_zero_indexed(usize::MAX - 1), OneIndexed::MAX);
    /// ```
    #[inline]
    #[track_caller]
    #[cfg_attr(verus_only, verus_spec(out =>
        requires index < usize::MAX,
        ensures out.value() == index + 1,
    ))]
    pub const fn from_zero_indexed(index: usize) -> Self {
        assert!(index < usize::MAX, "one-based position overflow");
        Self::new(index + 1).unwrap()
    }

    /// Return the one-based value.
    ///
    /// ```
    /// use repo_reaper_one_indexed::OneIndexed;
    ///
    /// assert_eq!(OneIndexed::MIN.get(), 1);
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(n => ensures n == self.value(), n > 0,))]
    pub const fn get(self) -> usize {
        self.0.get()
    }

    /// Return the corresponding zero-based index.
    ///
    /// ```
    /// use repo_reaper_one_indexed::OneIndexed;
    ///
    /// assert_eq!(OneIndexed::MIN.to_zero_indexed(), 0);
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(i => ensures i + 1 == self.value(),))]
    pub const fn to_zero_indexed(self) -> usize {
        self.get() - 1
    }

    /// Advance by `count`, returning `None` on overflow.
    ///
    /// ```
    /// use repo_reaper_one_indexed::OneIndexed;
    ///
    /// assert_eq!(OneIndexed::MIN.checked_add(2), OneIndexed::new(3));
    /// assert_eq!(OneIndexed::MAX.checked_add(1), None);
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(out =>
        ensures
            out.is_some() == (self.value() + count <= usize::MAX),
            out matches Some(n) ==> n.value() == self.value() + count,
    ))]
    pub const fn checked_add(self, count: usize) -> Option<Self> {
        match self.get().checked_add(count) {
            Some(value) => Self::new(value),
            None => None,
        }
    }

    /// Move back by `count`, returning `None` before the first position.
    ///
    /// ```
    /// use repo_reaper_one_indexed::OneIndexed;
    ///
    /// let line = OneIndexed::new(5).unwrap();
    /// assert_eq!(line.checked_sub(4), Some(OneIndexed::MIN));
    /// assert_eq!(line.checked_sub(5), None);
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(out =>
        ensures
            out.is_some() == (count < self.value()),
            out matches Some(n) ==> n.value() + count == self.value(),
    ))]
    pub const fn checked_sub(self, count: usize) -> Option<Self> {
        match self.get().checked_sub(count) {
            Some(value) => Self::new(value),
            None => None,
        }
    }
}
