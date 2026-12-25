//! One-based positions for source lines and search results.
//!
//! The optional `serde` feature encodes positions as integers and rejects
//! zero during deserialization.
//!
//! ```
//! use repo_reaper_one_indexed::OneIndexed;
//!
//! let lines = ["first", "second"];
//! let line = OneIndexed::new(2).unwrap();
//! assert_eq!(lines[line.to_zero_indexed()], "second");
//! assert_eq!(format!("main.rs:{line}"), "main.rs:2");
//! ```
#![no_std]

use core::fmt;

mod index;
pub use index::OneIndexed;

impl Default for OneIndexed {
    fn default() -> Self {
        Self::MIN
    }
}

impl fmt::Display for OneIndexed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.get().fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        for n in [1, 2, usize::MAX - 1, usize::MAX] {
            let index = OneIndexed::new(n).unwrap();
            assert_eq!(index.get(), n);
            assert_eq!(
                OneIndexed::from_zero_indexed(index.to_zero_indexed()),
                index
            );
        }
    }

    #[test]
    #[should_panic(expected = "one-based position overflow")]
    fn unrepresentable_index_does_not_alias_the_last_position() {
        OneIndexed::from_zero_indexed(usize::MAX);
    }

    #[test]
    fn offsets_are_exact_at_both_limits() {
        let span = usize::MAX - 1;
        assert_eq!(OneIndexed::MIN.checked_add(span), Some(OneIndexed::MAX));
        assert_eq!(OneIndexed::MAX.checked_sub(span), Some(OneIndexed::MIN));
        assert_eq!(OneIndexed::MIN.checked_add(usize::MAX), None);
        assert_eq!(OneIndexed::MIN.checked_sub(usize::MAX), None);
        assert_eq!(OneIndexed::MAX.checked_add(0), Some(OneIndexed::MAX));
        assert_eq!(OneIndexed::MIN.checked_sub(0), Some(OneIndexed::MIN));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn json_is_a_positive_integer() {
        let line = OneIndexed::new(42).unwrap();
        assert_eq!(serde_json::to_string(&line).unwrap(), "42");
        assert_eq!(serde_json::from_str::<OneIndexed>("42").unwrap(), line);
        assert!(serde_json::from_str::<OneIndexed>("0").is_err());
    }
}
