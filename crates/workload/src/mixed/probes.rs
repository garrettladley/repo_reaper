//! One identifier and one quoted fragment per sampled file at most.
use std::collections::HashSet;

use super::key;

const POOL_PER_KIND: usize = 32_768;

pub struct Probe {
    pub needle: String,
    pub quoted: bool,
}

pub fn word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

pub struct Bank {
    seed: u64,
    names: HashSet<String>,
    phrases: HashSet<String>,
}

impl Bank {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            names: HashSet::new(),
            phrases: HashSet::new(),
        }
    }

    pub fn offer(&mut self, seed: u64, text: &str) {
        if self.names.len() < POOL_PER_KIND {
            // Prefer identifiers with a case change, separator or non-ASCII
            // letter. Ordinary longer names still have a chance in prose.
            let mut best = (0, "");
            for value in text.split(|c| !word(c)) {
                if !(6..=64).contains(&value.len()) || !value.chars().any(char::is_alphabetic) {
                    continue;
                }
                let shaped = !value.is_ascii()
                    || value.contains('_')
                    || value
                        .as_bytes()
                        .windows(2)
                        .any(|b| b[0].is_ascii_lowercase() && b[1].is_ascii_uppercase());
                if !shaped && value.len() < 10 {
                    continue;
                }
                let rank = (key(seed, value) >> 1) | (u64::from(shaped) << 63);
                if rank > best.0 && !self.names.contains(value) {
                    best = (rank, value);
                }
            }
            if !best.1.is_empty() {
                self.names.insert(best.1.to_owned());
            }
        }
        if self.phrases.len() < POOL_PER_KIND {
            let mut best = (0, "");
            for line in text.lines() {
                for quote in ['"', '\'', '\x60'] {
                    let mut parts = line.split(quote);
                    parts.next();
                    while let (Some(value), Some(_)) = (parts.next(), parts.next()) {
                        let value = value.trim();
                        if !(12..=96).contains(&value.len())
                            || value.contains(['"', '\\'])
                            || value.chars().any(char::is_control)
                            || value
                                .split_whitespace()
                                .filter(|w| w.chars().any(char::is_alphabetic))
                                .nth(1)
                                .is_none()
                        {
                            continue;
                        }
                        let rank = key(seed, value);
                        if rank > best.0 && !self.phrases.contains(value) {
                            best = (rank, value);
                        }
                    }
                }
            }
            if !best.1.is_empty() {
                self.phrases.insert(best.1.to_owned());
            }
        }
    }

    pub fn finish(self) -> Vec<Probe> {
        let mut out = Vec::new();
        for (quoted, pool) in [(false, self.names), (true, self.phrases)] {
            let mut pool = pool
                .into_iter()
                .map(|s| (key(self.seed, &s), s))
                .collect::<Vec<_>>();
            pool.sort_unstable();
            out.extend(pool.into_iter().map(|(_, needle)| Probe { needle, quoted }));
        }
        out
    }
}
