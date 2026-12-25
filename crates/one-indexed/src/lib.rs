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

    #[cfg(feature = "serde")]
    #[test]
    fn json_is_a_positive_integer() {
        let line = OneIndexed::new(42).unwrap();
        assert_eq!(serde_json::to_string(&line).unwrap(), "42");
        assert_eq!(serde_json::from_str::<OneIndexed>("42").unwrap(), line);
        assert!(serde_json::from_str::<OneIndexed>("0").is_err());
    }
}
