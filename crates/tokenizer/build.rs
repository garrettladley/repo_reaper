//! Two bits per Unicode scalar. Deduplicate identical 256-scalar pages
//! so scripts that share the same behavior share the same storage.
use std::{env, fs, path::PathBuf};

fn category(code: u32) -> u8 {
    match char::from_u32(code) {
        Some(c) if unicode_ident::is_xid_continue(c) => {
            if c.to_lowercase().eq(std::iter::once(c)) {
                1
            } else {
                2
            }
        }
        _ => 0,
    }
}

fn main() -> std::io::Result<()> {
    println!("cargo::rerun-if-changed=build.rs");
    let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut pages = Vec::new();
    let mut data = Vec::<[u8; 64]>::new();
    for page in 0..=(char::MAX as u32 >> 8) {
        let block = std::array::from_fn(|i| {
            let first = page * 256 + i as u32 * 4;
            (0..4).fold(0, |bits, lane| {
                bits | (category(first + lane) << (2 * lane))
            })
        });
        let index = data.iter().position(|b| b == &block).unwrap_or_else(|| {
            data.push(block);
            data.len() - 1
        });
        pages.extend_from_slice(&u16::try_from(index).unwrap().to_le_bytes());
    }
    fs::write(dir.join("pages.bin"), pages)?;
    fs::write(dir.join("classes.bin"), data.as_flattened())
}
