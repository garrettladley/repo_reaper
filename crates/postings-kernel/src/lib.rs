//! Set operations over strictly increasing posting lists.

/// Returns the values present in both strictly increasing lists.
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
