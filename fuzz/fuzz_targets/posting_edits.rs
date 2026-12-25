#![no_main]

use std::collections::BTreeMap;

use libfuzzer_sys::fuzz_target;
use repo_reaper_search_kernel::{lower_bound, next_common, remove, upsert};

fuzz_target!(|bytes: &[u8]| {
    let mut map = BTreeMap::new();
    let mut rows = Vec::new();
    for step in bytes.as_chunks::<2>().0.iter().take(1024) {
        // Keep the key space small to exercise replacement and interior deletion.
        let key = u32::from(step[0]) * 0x0101_0101;
        let value = step[1];
        if value & 1 == 0 {
            assert_eq!(remove(&mut rows, key), map.remove(&key).is_some());
        } else {
            let at = upsert(&mut rows, key, value);
            map.insert(key, value);
            assert_eq!(rows[at], (key, value));
        }
        let next = rows.get(lower_bound(&rows, key)).copied();
        assert_eq!(next, map.range(key..).next().map(|(&k, &v)| (k, v)));
    }
    assert!(rows.iter().copied().eq(map.iter().map(|(&k, &v)| (k, v))));

    let other: BTreeMap<_, _> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .take(1024)
        .map(|pair| (u32::from(pair[1]) * 0x0101_0101, pair[0]))
        .collect();
    let right: Vec<_> = other.iter().map(|(&k, &v)| (k, v)).collect();
    let mut expected = map.keys().filter(|k| other.contains_key(k));
    let (mut i, mut j) = (0, 0);
    loop {
        (i, j) = next_common(&rows, &right, i, j);
        assert!(i <= rows.len() && j <= right.len());
        let (Some(a), Some(b)) = (rows.get(i), right.get(j)) else {
            assert!(expected.next().is_none());
            break;
        };
        assert_eq!(a.0, b.0);
        assert_eq!(expected.next(), Some(&a.0));
        i += 1;
        j += 1;
    }
});
