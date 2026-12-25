//! Exhaustive, case-sensitive labels. All overlapping occurrences count.
use std::{fs, path::Path};

use aho_corasick::{AhoCorasick, AhoCorasickKind};
use repo_reaper_one_indexed::OneIndexed;
use serde_json::{Value, json};

use super::{
    Result,
    probes::{Probe, word},
};

#[derive(Default)]
struct Matches {
    files: usize,
    lines: Vec<(usize, OneIndexed)>,
}

impl Matches {
    fn record(&mut self, file: usize, line: OneIndexed) {
        if self.full() || self.lines.last() == Some(&(file, line)) {
            return;
        }
        if self
            .lines
            .last()
            .is_none_or(|&(previous, _)| previous != file)
        {
            self.files += 1;
        }
        self.lines.push((file, line));
    }

    fn full(&self) -> bool {
        self.files > 10 || self.lines.len() > 64
    }

    fn example(&self, probe: &Probe, names: &[String]) -> Value {
        let literal = &probe.needle;
        let mut results = Vec::with_capacity(self.files);
        for lines in self.lines.chunk_by(|a, b| a.0 == b.0) {
            let evidence = lines
                .iter()
                .map(|&(_, line)| json!({"start_line":line, "end_line":line, "snippet":literal}))
                .collect::<Vec<_>>();
            results.push(json!({"path":names[lines[0].0],"content":literal,
                "relevant":true,"rank":1,"evidence":evidence}));
        }
        let (query, shape) = if probe.quoted {
            (format!("\"{literal}\""), "navigational")
        } else {
            (literal.clone(), "identifier")
        };
        json!({"query":query, "query_shape":shape, "results":results,
               "narrative":"Locate all files containing this exact identifier or quoted fragment"})
    }
}

fn scan(root: &Path, paths: &[String], probes: &[Probe]) -> Result<Vec<Matches>> {
    let matcher = AhoCorasick::builder()
        .kind(Some(AhoCorasickKind::ContiguousNFA))
        .build(probes.iter().map(|p| &p.needle))?;
    let mut hits: Vec<_> = probes.iter().map(|_| Matches::default()).collect();
    for (file, path) in paths.iter().enumerate() {
        let text = fs::read_to_string(root.join(path))?;
        for (line_no, line) in text.lines().enumerate() {
            for m in matcher.find_overlapping_iter(line.as_bytes()) {
                let index = m.pattern().as_usize();
                if !probes[index].quoted
                    && (line[..m.start()].chars().next_back().is_some_and(word)
                        || line[m.end()..].chars().next().is_some_and(word))
                {
                    continue;
                }
                hits[index].record(file, OneIndexed::from_zero_indexed(line_no));
            }
        }
    }
    Ok(hits)
}

pub fn labels(root: &Path, paths: &[String], probes: &[Probe], limit: usize) -> Result<Vec<Value>> {
    let hits = scan(root, paths, probes)?;
    // Omit an overfull probe entirely. A truncated list of relevant
    // files would give a spurious advantage to some orderings.
    let eligible = probes
        .iter()
        .zip(&hits)
        .filter(|(_, h)| !h.full() && h.files != 0);
    let mut names = eligible.clone().filter(|(p, _)| !p.quoted);
    let mut fragments = eligible.filter(|(p, _)| p.quoted);
    let mut examples = Vec::new();
    while examples.len() < limit {
        let pair = if examples.len() % 2 == 0 {
            names.next().or_else(|| fragments.next())
        } else {
            fragments.next().or_else(|| names.next())
        };
        let Some((probe, matched)) = pair else { break };
        examples.push(matched.example(probe, paths));
    }
    Ok(examples)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    quickcheck::quickcheck! {
        fn bounded_records_equal_a_set_or_reject(events: Vec<(u8, u8)>, narrow: bool) -> bool {
            let mut hits: Vec<_> = events.into_iter().map(|(file, line)| {
                let file = usize::from(file % if narrow { 7 } else { 13 });
                (file, OneIndexed::from_zero_indexed(usize::from(line)))
            }).collect();
            hits.sort_unstable();
            let files: BTreeSet<_> = hits.iter().map(|p| p.0).collect();
            let expected: BTreeSet<_> = hits.iter().copied().collect();
            let mut result = Matches::default();
            for (file, line) in hits {
                result.record(file, line);
            }
            if result.full() {
                files.len() > 10 || expected.len() > 64
            } else {
                result.files == files.len() && result.lines.into_iter().eq(expected)
            }
        }
    }

    #[test]
    fn overlapping_needles_whole_identifiers_and_many_matches() {
        let root = tempfile::tempdir().unwrap();
        let mut paths = Vec::new();
        for i in 0..11 {
            let path = i.to_string();
            let text = if i == 0 {
                format!(
                    "commonName\nδneedle _needle needleβ\r\nneedle needle\nabcabcab\n{}",
                    "overflow\n".repeat(65)
                )
            } else {
                "commonName\n".to_owned()
            };
            fs::write(root.path().join(&path), text).unwrap();
            paths.push(path);
        }
        let probes: Vec<_> = ["needle", "abcabc", "bcab", "commonName", "overflow"]
            .into_iter()
            .map(|s| Probe {
                needle: s.to_owned(),
                quoted: s.contains("cab"),
            })
            .collect();
        let hits = scan(root.path(), &paths, &probes).unwrap();
        assert_eq!(hits[0].lines, [(0, OneIndexed::new(3).unwrap())]);
        assert_eq!(hits[1].lines, [(0, OneIndexed::new(4).unwrap())]);
        assert_eq!(hits[2].lines, [(0, OneIndexed::new(4).unwrap())]);
        assert_eq!(labels(root.path(), &paths, &probes, 16).unwrap().len(), 3);
    }
}
