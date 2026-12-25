use core::num::NonZeroUsize;

#[cfg(verus_only)]
use vstd::prelude::*;

/// A position counted from one. Use [`Self::from_zero_indexed`] with
/// `enumerate()` and [`Self::new`] for positions read from input.
///
/// ```
/// use repo_reaper_one_indexed::OneIndexed;
///
/// let rank = OneIndexed::from_zero_indexed(0);
/// assert_eq!(rank, OneIndexed::MIN);
/// assert_eq!(rank.get(), 1);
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

    /// Convert a zero-based index, saturating at [`Self::MAX`].
    ///
    /// ```
    /// use repo_reaper_one_indexed::OneIndexed;
    ///
    /// assert_eq!(OneIndexed::from_zero_indexed(2).get(), 3);
    /// assert_eq!(OneIndexed::from_zero_indexed(usize::MAX), OneIndexed::MAX);
    /// ```
    #[inline]
    #[cfg_attr(verus_only, verus_spec(out =>
        ensures out.value() == if index < usize::MAX { index + 1 } else { usize::MAX as int },
    ))]
    pub const fn from_zero_indexed(index: usize) -> Self {
        Self::new(index.saturating_add(1)).unwrap()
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

    /// Move forward by a count, stopping at [`Self::MAX`].
    ///
    /// ```
    /// use repo_reaper_one_indexed::OneIndexed;
    ///
    /// assert_eq!(OneIndexed::MIN.saturating_add(2).get(), 3);
    /// assert_eq!(OneIndexed::MAX.saturating_add(1), OneIndexed::MAX);
    /// ```
    #[must_use]
    #[inline]
    #[cfg_attr(verus_only, verus_spec(out =>
        ensures out.value() == if self.value() + count <= usize::MAX {
            self.value() + count
        } else {
            usize::MAX as int
        },
    ))]
    pub const fn saturating_add(self, count: usize) -> Self {
        Self::new(self.get().saturating_add(count)).unwrap()
    }

    /// Move back by a count, stopping at [`Self::MIN`].
    ///
    /// ```
    /// use repo_reaper_one_indexed::OneIndexed;
    ///
    /// let line = OneIndexed::new(5).unwrap();
    /// assert_eq!(line.saturating_sub(2).get(), 3);
    /// assert_eq!(line.saturating_sub(5), OneIndexed::MIN);
    /// ```
    #[must_use]
    #[inline]
    #[cfg_attr(verus_only, verus_spec(out =>
        ensures out.value() == if count < self.value() { self.value() - count } else { 1int },
    ))]
    pub const fn saturating_sub(self, count: usize) -> Self {
        Self::from_zero_indexed(self.to_zero_indexed().saturating_sub(count))
    }
}
