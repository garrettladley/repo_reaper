//! Set operations over strictly increasing posting lists.
//!
//! A posting list holds `u32` document ids in ascending order without repeats. Both functions
//! need that order from their inputs and keep it in their output, so calls can be nested. They
//! don't check it: a list that is out of order or has repeats never panics, but the result is
//! unspecified.
//!
//! The Lean proofs in `verification/aeneas` cover these functions.
//!
//! ```
//! use repo_reaper_postings_kernel::{intersect, union};
//!
//! let parse = [1, 4, 7, 9];
//! let query = [2, 4, 9];
//! let regex = [3, 7, 9];
//!
//! // Documents that contain "parse" and at least one of "query" or "regex".
//! assert_eq!(intersect(&parse, &union(&query, &regex)), [4, 7, 9]);
//! ```

/// Returns the values present in both strictly increasing lists.
///
/// The result is strictly increasing, and empty when the lists share nothing. It takes at most
/// `left.len() + right.len()` steps and stops at the end of either list.
///
/// ```
/// use repo_reaper_postings_kernel::intersect;
///
/// assert_eq!(intersect(&[1, 3, 5, 9], &[2, 3, 9, 10]), [3, 9]);
/// assert!(intersect(&[1, 3], &[2, 4]).is_empty());
/// ```
pub fn intersect(left: &[u32], right: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    let mut i = 0;
    let mut j = 0;
    while i < left.len() && j < right.len() {
        let l = left[i];
        let r = right[j];
        if l < r {
            i += 1;
        } else if r < l {
            j += 1;
        } else {
            out.push(l);
            i += 1;
            j += 1;
        }
    }
    out
}

/// Returns the values present in either strictly increasing list.
///
/// The result is strictly increasing: a value in both lists appears once. It takes at most
/// `left.len() + right.len()` steps.
///
/// ```
/// use repo_reaper_postings_kernel::union;
///
/// assert_eq!(union(&[1, 3, 5], &[2, 3, 9]), [1, 2, 3, 5, 9]);
/// assert_eq!(union(&[], &[4, 8]), [4, 8]);
/// ```
pub fn union(left: &[u32], right: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    let mut i = 0;
    let mut j = 0;
    while i < left.len() && j < right.len() {
        let l = left[i];
        let r = right[j];
        if l < r {
            out.push(l);
            i += 1;
        } else if r < l {
            out.push(r);
            j += 1;
        } else {
            out.push(l);
            i += 1;
            j += 1;
        }
    }
    append_from(&mut out, left, i);
    append_from(&mut out, right, j);
    out
}

/// Appends `list[from..]` to `out`.
fn append_from(out: &mut Vec<u32>, list: &[u32], from: usize) {
    let mut i = from;
    while i < list.len() {
        out.push(list[i]);
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::{intersect, union};

    #[test]
    fn intersect_keeps_only_shared_values() {
        assert_eq!(intersect(&[1, 3, 5, 9], &[2, 3, 9, 10]), [3, 9]);
        assert!(intersect(&[], &[1]).is_empty());
    }

    #[test]
    fn union_merges_without_duplicates() {
        assert_eq!(union(&[1, 3, 5], &[2, 3, 9]), [1, 2, 3, 5, 9]);
        assert_eq!(union(&[], &[1]), [1]);
    }
}
