#![no_main]

use std::collections::BTreeMap;

use libfuzzer_sys::fuzz_target;
use repo_reaper_search_kernel::{lower_bound, remove, upsert};

fuzz_target!(|bytes: &[u8]| {
    let mut map = BTreeMap::new();
    let mut rows = Vec::new();
    for step in bytes.chunks_exact(2).take(1024) {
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
    assert!(rows.into_iter().eq(map));
});
