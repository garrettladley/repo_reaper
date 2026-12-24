//! Replay bytes: case, signed offset from the last byte of a block, size,
//! layout, then a little-endian u64 seed. Missing bytes are zero.
#![no_main]

use libfuzzer_sys::fuzz_target;
use regex::Regex;
use repo_reaper_regex_search::signature_admits;

const BLOCK: usize = 16 * 1024;
const WORD: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_";

fuzz_target!(|input: &[u8]| {
    let mut bytes = [0; 12];
    let n = bytes.len().min(input.len());
    bytes[..n].copy_from_slice(&input[..n]);
    let [case, offset, size, layout, ..] = bytes;
    let mut seed = u64::from_le_bytes(bytes[4..].try_into().unwrap());
    let case = case % 8;
    let len = match case {
        0 | 1 => 64,
        2 => 6,
        3 => 2,
        4 | 5 => 6 + usize::from(size % 91),
        _ => 1 + usize::from(size % 96),
    };
    let mut needle: String = (0..len)
        .map(|_| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            char::from(WORD[(seed >> 32) as usize % WORD.len()])
        })
        .collect();
    match case {
        // Cut the required 64-byte prefix inside a scalar.
        1 => needle.insert(63 - usize::from(size % 3), '🦀'),
        7 => needle.insert(0, '🦀'),
        _ => {}
    }

    let boundary = BLOCK * (1 + usize::from(layout & 1));
    let start = (boundary - 1).saturating_add_signed(isize::from(offset as i8));
    let mut content = " ".repeat(start);
    content.push_str(&needle);
    let pattern = match case {
        3 if layout & 2 == 0 => format!(r"\b{needle}\b"),
        3 => format!(r"(?-u:\b{needle}\b)"),
        4 | 5 => {
            // Both sides must match, but they can occur in different blocks.
            content.push_str(&"\n".repeat(BLOCK + 63));
            content.push_str("finish");
            if case == 4 {
                format!("(?s){needle}.*finish")
            } else {
                format!("(?s)(?:missing|{needle}).*(?:finish|absent)")
            }
        }
        6 => format!("(?:missing|{needle})"),
        _ => needle,
    };
    if layout & 4 != 0 {
        content.push_str("🍎\n");
    }
    if layout & 8 != 0 {
        content.push_str(&" ".repeat(BLOCK));
    }

    assert!(Regex::new(&pattern).unwrap().is_match(&content));
    assert!(
        signature_admits(&pattern, &content),
        "{pattern:?} at {start}"
    );
});
