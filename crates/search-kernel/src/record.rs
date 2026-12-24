//! Validate the frame returned by a bounded read through a NUL delimiter.

#[cfg(verus_only)]
use vstd::prelude::*;

/// Return the payload length of a nonempty, terminated path within budget.
/// The reader stops at the first delimiter.
#[inline]
#[cfg_attr(verus_only, verus_spec(out =>
    ensures
        out.is_some() <==> (2 <= record.len() && record.len() - 1 <= limit && record@[record.len()-1] == 0),
        out matches Some(n) ==> n > 0 && n <= limit && n+1 == record.len() && record@[n as int] == 0,
))]
pub fn path_size(record: &[u8], limit: usize) -> Option<usize> {
    if record.len() < 2 {
        return None;
    }
    let n = record.len() - 1;
    if n > limit || record[n] != 0 {
        None
    } else {
        Some(n)
    }
}

#[cfg(test)]
mod tests {
    use super::path_size;

    quickcheck::quickcheck! {
        fn accepts_only_nonempty_terminated_records(bytes:Vec<u8>, end:bool, limit:u8)->bool {
            let mut bytes=bytes;
            if end {bytes.push(0);}
            let limit=usize::from(limit);
            let expected=bytes.strip_suffix(&[0]).filter(|v| !v.is_empty() && v.len()<=limit).map(|v|v.len());
            path_size(&bytes,limit)==expected
        }
    }
}
