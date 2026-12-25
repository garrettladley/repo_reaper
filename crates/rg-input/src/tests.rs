use std::{fs, path::Path};

use anyhow::{Context, Result, ensure};
use repo_reaper_one_indexed::OneIndexed;
use repo_reaper_text_kernel::checked_line_range;
use serde_json::json;

use super::{
    Block, Pending, Scope, read,
    verify::{Regions, verified},
};

fn event(kind: &str, file: &Path, first: usize, text: &str) -> String {
    format!(
        "{}\n",
        json!({"type": kind, "data": {"path":{"text":file}, "line_number":first, "lines":{"text":text}}})
    )
}

#[test]
fn ordered_verified_regions_from_mixed_streams() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("source.ext");
    let source = "one\nλ\r\nthird\nfourth\nmissing\nlast";
    fs::write(&path, source).unwrap();
    let input = [
        event("context", &path, 1, "one\n"),
        event("match", &path, 6, "last"),
        event("match", &path, 3, "third\nfourth\n"),
        event("context", &path, 2, "λ\r\nthird\n"),
        event("match", &path, 3, "third\n"),
    ]
    .concat();
    let scope = Scope::new(tmp.path()).unwrap();
    let matches = read(input.as_bytes(), &scope).unwrap();
    assert_eq!(
        matches[Path::new("source.ext")],
        [
            Block {
                first_line: OneIndexed::MIN,
                start_byte: 0,
                content: "one\nλ\r\nthird\nfourth\n".into()
            },
            Block {
                first_line: OneIndexed::new(6).unwrap(),
                start_byte: source.find("last").unwrap(),
                content: "last".into()
            },
        ]
    );
    let context = event("context", &path, 1, "one\n");
    assert!(read(context.as_bytes(), &scope).unwrap().is_empty());
}

#[test]
fn validates_bytes_and_off_by_one_ranges() {
    let tmp = tempfile::tempdir().unwrap();
    let file = tmp.path().join("source");
    fs::write(&file, "one\nsecond").unwrap();
    let scope = Scope::new(&file).unwrap();
    let encoded = |offset| {
        json!({
        "type":"match","data":{"path":{"text":file},"lines":{"bytes":"b25lCg=="}, "absolute_offset":offset, "line_number":1}
    }).to_string()
    };
    let matches = read(encoded(0).as_bytes(), &scope).unwrap();
    assert_eq!(matches[Path::new("source")][0].content, "one\n");
    for bad in [
        encoded(1),
        event("context", &file, 1, "old\n"),
        event("match", &file, 0, "one\n"),
        event("match", &file, 1, "one"),
        event("match", &file, usize::MAX, "one\n"),
        event("match", &file, 1, ""),
        event("unknown", &file, 1, "one\n"),
        event("match", &file, 2, "second\n"),
        "not JSON".into(),
    ] {
        assert!(read(bad.as_bytes(), &scope).is_err(), "{bad}");
    }
}

#[test]
fn outside_sibling_and_symlink_are_out_of_scope() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("src");
    fs::create_dir(&root).unwrap();
    let other = tmp.path().join("outside");
    let file = root.join("one");
    let sibling = root.join("two");
    for path in [&file, &sibling, &other] {
        fs::write(path, "data").unwrap();
    }
    let rejects = |scope: &Path, path: &Path| {
        assert!(
            read(
                event("match", path, 1, "data").as_bytes(),
                &Scope::new(scope).unwrap()
            )
            .is_err()
        );
    };
    rejects(&file, &sibling);
    rejects(&root, &other);
    #[cfg(unix)]
    {
        let link = root.join("link");
        std::os::unix::fs::symlink(&other, &link).unwrap();
        rejects(&root, &link);
    }
}

#[test]
fn reopened_files_stay_under_the_original_root() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("src");
    fs::create_dir_all(dir.join(".git")).unwrap();
    fs::create_dir(dir.join("sub")).unwrap();
    for name in ["../outside", ".git/config", "two", "one"] {
        fs::write(dir.join(name), "data").unwrap();
    }
    let root = Scope::new(&dir).unwrap();
    let single = Scope::new(&dir.join("one")).unwrap();
    for bad in ["../outside", "sub/../two", ".git/config", "sub"] {
        assert!(root.read(Path::new(bad)).is_err(), "{bad}");
    }
    assert!(root.read(&tmp.path().join("outside")).is_err());
    assert!(single.read(Path::new("two")).is_err());
    assert_eq!(single.read(Path::new("one")).unwrap(), "data");
    assert_eq!(root.read(Path::new("two")).unwrap(), "data");
    assert!(single.relative(&single.root().join("child")).is_err());
}

#[test]
fn resolved_names_include_hard_links_and_unicode() {
    let tmp = tempfile::tempdir().unwrap();
    let primary = tmp.path().join("動作-é");
    let alias = tmp.path().join("other");
    fs::write(&primary, "abc").unwrap();
    fs::hard_link(&primary, &alias).unwrap();
    let scope = Scope::new(tmp.path()).unwrap();
    for raw in [&primary, &alias, &primary] {
        let canonical = raw.canonicalize().unwrap();
        let name = scope.relative(&canonical).unwrap();
        assert_eq!(scope.read(&name).unwrap(), "abc");
    }
}

#[cfg(unix)]
#[test]
fn resolved_aliases_work_and_replaced_ancestors_are_rejected() {
    use std::os::unix::fs::symlink;
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("src");
    let dir = root.join("dir");
    let other = tmp.path().join("other");
    fs::create_dir_all(&dir).unwrap();
    fs::create_dir(&other).unwrap();
    fs::write(dir.join("name"), "inside").unwrap();
    fs::write(other.join("name"), "outside").unwrap();
    let link = root.join("alias");
    symlink(&dir, &link).unwrap();
    let scope = Scope::new(&root).unwrap();
    let canonical = link.join("name").canonicalize().unwrap();
    let rel = scope.relative(&canonical).unwrap();
    assert_eq!(scope.read(&rel).unwrap(), "inside");
    fs::rename(&dir, root.join("old")).unwrap();
    symlink(&other, &dir).unwrap();
    assert!(scope.read(&rel).is_err());
}

quickcheck::quickcheck! {
    fn only_connected_matched_lines_are_retained(events:Vec<(u8,u8,bool)>) -> bool {
        let mut input = Vec::new();
        let mut reference = [0u8; 32];
        for (a,b,matched) in events {
            let lo = usize::from(a % 32);
            let hi = (lo + 1 + usize::from(b % 8)).min(32);
            input.push((lo,hi,matched));
            for seen in &mut reference[lo..hi] { *seen |= 1 + matched as u8; }
        }
        let mut expected = [false;32];
        for i in 0..32 {
            if reference[i]==0 {continue;}
            let mut lo=i;
            while lo>0 && reference[lo-1]!=0 {lo-=1;}
            expected[i]=reference[lo..].iter().take_while(|&&x| x!=0).any(|&x| x>=2);
        }
        let mut result = [false;32];
        let mut previous = None;
        input.sort_unstable_by_key(|row| row.0);
        let mut regions = Regions::default();
        for (lo, hi, matched) in input {
            regions.push(OneIndexed::from_zero_indexed(lo), lo, &"x".repeat(hi - lo), matched);
        }
        for block in regions.finish() {
            let lo=block.start_byte;
            let hi=lo+block.content.len();
            if previous.is_some_and(|p| p>=lo) || block.first_line.to_zero_indexed()!=lo {return false;}
            result[lo..hi].fill(true);
            previous = Some(hi);
        }
        expected == result
    }
}

#[test]
fn parallel_reads_retain_alias_context_and_reject_stale_rows() {
    let tmp = tempfile::tempdir().unwrap();
    let scope = Scope::new(tmp.path()).unwrap();
    let root = scope.root();
    let mut input = String::new();
    for i in 0..12 {
        let path = root.join(i.to_string());
        fs::write(&path, "prelude\nneedle\n").unwrap();
        input.push_str(&event("match", &path, 2, "needle\n"));
    }
    let direct = read(input.as_bytes(), &scope).unwrap();
    assert_eq!(direct.len(), 12);
    assert_eq!(direct[Path::new("5")][0].content, "needle\n");
    let mut more = input.clone();
    more.push_str(&event("context", &root.join("./5"), 1, "prelude\n"));
    let merged = read(more.as_bytes(), &scope).unwrap();
    assert_eq!(merged.len(), 12);
    assert_eq!(merged[Path::new("5")][0].content, "prelude\nneedle\n");
    fs::write(root.join("8"), "stale\n").unwrap();
    assert!(read(input.as_bytes(), &scope).is_err());
}

#[test]
fn split_streams_aliases_and_escaped_paths_share_one_block() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let file = root.join("quoted \"λ\".md");
    fs::create_dir(root.join("sub")).unwrap();
    let alias = root.join("sub/../quoted \"λ\".md");
    let source = "alpha\nβeta\nlast";
    fs::write(&file, source).unwrap();
    let scope = Scope::new(root).unwrap();
    let mut input = event("context", &file, 1, "alpha\n");
    for _ in 0..8500 {
        input.push_str("{\"type\":\"summary\",\"data\":{}}\r\n");
    }
    input.push_str(&event("match", &alias, 2, "βeta\n"));
    input.push_str(&event("context", &file, 3, "last"));
    input.pop();
    let rows = read(
        std::io::BufReader::with_capacity(3, input.as_bytes()),
        &scope,
    )
    .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows.values().next().unwrap(),
        &[Block {
            first_line: OneIndexed::MIN,
            start_byte: 0,
            content: source.to_owned()
        }]
    );
    input.push_str("\ninvalid\n");
    assert!(
        read(input.as_bytes(), &scope)
            .unwrap_err()
            .to_string()
            .contains("event 8504")
    );
}

#[test]
fn contiguous_runs_cannot_hide_stale_coordinates_or_split_lines() {
    let tmp = tempfile::tempdir().unwrap();
    let file = tmp.path().join("source");
    let scope = Scope::new(tmp.path()).unwrap();
    fs::write(&file, "α\r\nbeta\ngamma\n").unwrap();
    let record = |text: &str, line: usize, offset: Option<usize>| {
        format!(
            "{}\n",
            json!({
                "type":"match","data":{"path":{"text":file},"lines":{"text":text},"absolute_offset":offset,"line_number":line}
            })
        )
    };
    let row1 = record("α\r\n", 1, Some(0));
    let row2 = record("beta\n", 2, Some(4));
    let row3 = record("gamma\n", 3, Some(9));
    let valid = row1.clone() + &row2 + &row3;
    let (_, streams) = super::decode(&mut valid.as_bytes()).unwrap();
    assert_eq!(streams.values().next().unwrap().rows.len(), 1);
    assert!(read(valid.as_bytes(), &scope).is_ok());
    for input in [
        row1.clone() + &record("beta\n", 2, Some(5)) + &row3,
        record("α\r\n", 1, None) + &record("beta\n", 2, Some(usize::MAX)),
        row1.clone() + &record("bet", 2, Some(4)) + &record("a\ngamma\n", 3, Some(7)),
        row1.clone() + &record("", 2, Some(4)) + &row2,
        row1.clone() + &row2 + &record("gamma\n", 4, None),
        row1 + &record("beta\ngammA\n", 2, Some(4)),
    ] {
        assert!(read(input.as_bytes(), &scope).is_err(), "{input:?}");
    }
}

quickcheck::quickcheck! {
    fn merging_runs_preserves_separate_row_checks(
        events: Vec<(u8, bool, bool)>, corrupt: Option<(u8, u8)>
    ) -> bool {
        use super::Row;

        let mut source = String::new();
        let mut merged = Pending::default();
        let mut separate = Pending::default();
        for (i, (selector, matched, explicit)) in events.into_iter().enumerate() {
            let mut value = ["a\n", "\r\n", "中文\nλ\r\n", "\n"][usize::from(selector % 4)];
            let mut first = OneIndexed::from_zero_indexed(source.lines().count());
            let mut offset = explicit.then_some(source.len());
            source.push_str(value);
            if let Some((row, fault)) = corrupt
                && usize::from(row % 16) == i
            {
                match fault % 6 {
                    0 => offset = Some(usize::MAX),
                    1 => offset = Some(source.len()),
                    2 => first = OneIndexed::MAX,
                    3 => first = first.checked_add(1).unwrap(),
                    4 => value = "broken",
                    _ => value = "x\n",
                }
            }
            merged.push(first, offset, value, matched).unwrap();
            separate.text.push_str(value);
            separate.rows.push(Row {
                first, offset, lines: value.lines().count(), end: separate.text.len(), matched,
            });
        }
        let actual = verified::<3>(source.as_bytes(), 0, &merged).ok();
        actual == reference(&source, &merged).ok() && actual == reference(&source, &separate).ok()
    }
}

// Independent whole-file oracle. Resolve complete lines first, then merge
// their intervals without using the source cursor or incremental blocks.
#[derive(Clone, Copy, Debug)]
struct Span {
    lo: usize,
    hi: usize,
    matched: bool,
}

/// Merge only overlapping or touching intervals. A free-standing context
/// region cannot turn into a candidate by itself.
fn coalesce(spans: &mut [Span]) -> impl Iterator<Item = Span> + '_ {
    spans.sort_unstable_by_key(|s| s.lo);
    let mut rows = spans.iter().copied().peekable();
    std::iter::from_fn(move || {
        let mut current = rows.next()?;
        while let Some(next) = rows.next_if(|s| s.lo <= current.hi) {
            current.hi = current.hi.max(next.hi);
            current.matched |= next.matched;
        }
        Some(current)
    })
    .filter(|s| s.matched)
}

fn reference(source: &str, Pending { text, rows }: &Pending) -> Result<Vec<Block>> {
    let mut bounds = vec![0];
    bounds.extend(memchr::memchr_iter(b'\n', source.as_bytes()).map(|n| n + 1));
    if bounds.last() != Some(&source.len()) {
        bounds.push(source.len());
    }
    let mut spans = Vec::with_capacity(rows.len());
    let mut start_byte = 0;
    for row in rows {
        let value = &text[start_byte..row.end];
        start_byte = row.end;
        let (lo, hi) = checked_line_range(row.first, row.lines, bounds.len() - 1)
            .context("ripgrep line range is outside the current source")?;
        let start = bounds[lo];
        ensure!(
            row.offset.is_none_or(|offset| offset == start) && &source[start..bounds[hi]] == value,
            "ripgrep coordinates or text do not match current source"
        );
        spans.push(Span {
            lo,
            hi,
            matched: row.matched,
        });
    }
    Ok(coalesce(&mut spans)
        .map(|s| Block {
            first_line: OneIndexed::from_zero_indexed(s.lo),
            start_byte: bounds[s.lo],
            content: source[bounds[s.lo]..bounds[s.hi]].to_owned(),
        })
        .collect())
}

quickcheck::quickcheck! {
    fn sparse_validation_matches_full_line_table(
        sample: Vec<u8>, events: Vec<(u8,u8,bool,bool)>, fault: Option<(u8,u8)>
    ) -> bool {
        let mut source=String::new();
        let mut bounds=vec![0];
        for i in sample {
            source.push_str(["αβγ\n","\r\n","hello\n","\n","音楽🎶\n","q\rλ\n"][usize::from(i)%6]);
            bounds.push(source.len());
        }
        source.push_str("last🦀");
        bounds.push(source.len());
        let mut pending=Pending::default();
        for (i,(start,n,explicit,matched)) in events.into_iter().enumerate() {
            let lo=usize::from(start)%(bounds.len()-1);
            let hi=(lo+1+usize::from(n)%8).min(bounds.len()-1);
            let mut value=&source[bounds[lo]..bounds[hi]];
            let mut first=OneIndexed::from_zero_indexed(lo);
            let mut at=explicit.then_some(bounds[lo]);
            if let Some((index,mode))=fault && usize::from(index%10)==i {
                match mode%8 {
                    0=>first=OneIndexed::MIN,1=>first=OneIndexed::MAX,2=>at=Some(usize::MAX),
                    3=>at=Some(bounds[lo]+1),4=>first=first.checked_add(1).unwrap(),
                    5=>value="wrong\n",6=>value="last",
                    _=>value="αβγ",
                }
            }
            pending.push(first, at, value,matched).unwrap();
        }
        let expected = reference(&source,&pending).ok();
        let data = source.as_bytes();
        verified::<1>(data,0,&pending).ok()==expected &&
        verified::<3>(data,u64::MAX,&pending).ok()==expected &&
        verified::<17>(data,data.len() as u64,&pending).ok()==expected &&
        verified::<65536>(data,13,&pending).ok()==expected
    }
}

#[test]
fn seeded_overlap_checks_match_whole_file_ranges() {
    use quickcheck::{Arbitrary, Gen};

    let long = format!("{}\r\n", "α".repeat(256));
    let samples = ["\n", "q\n", "\r\n", "λ\r\n", "音楽🎶\n", &long];
    for case in 0..128_u64 {
        let seed = 0x5eed_cafe ^ case;
        let mut rng = Gen::from_size_and_seed(1024, seed);
        let mut source = String::new();
        let mut bounds = vec![0];
        // Dense runs and long lines place the requested LF on either
        // side of the initial estimate and across read boundaries.
        let choices = &samples[..[2, 5, 6][case as usize % 3]];
        for _ in 0..1024 {
            source.push_str(rng.choose(choices).unwrap());
            bounds.push(source.len());
        }
        source.push_str("tail🦀");
        bounds.push(source.len());

        let mut rows = Pending::default();
        if case.is_multiple_of(2) {
            rows.push(OneIndexed::MIN, Some(0), &source, false).unwrap();
        }
        let mut lo = 0;
        while lo < bounds.len() - 1 {
            let hi = (lo + 1 + usize::from(u8::arbitrary(&mut rng) % 8)).min(bounds.len() - 1);
            let text = &source[bounds[lo]..bounds[hi]];
            let first = OneIndexed::from_zero_indexed(lo);
            rows.push(first, None, text, true).unwrap();
            if bool::arbitrary(&mut rng) {
                rows.push(first, Some(bounds[lo]), text, false).unwrap();
            }
            lo += rng
                .choose(&[8, 9, 31, 32, 33, 63, 64, 65, 127, 128, 129])
                .unwrap();
        }
        let check = |rows: &Pending, valid| {
            let expected = reference(&source, rows).ok();
            assert_eq!(expected.is_some(), valid, "seed {seed}");
            let bytes = source.as_bytes();
            assert_eq!(verified::<63>(bytes, 0, rows).ok(), expected, "seed {seed}");
            assert_eq!(
                verified::<65536>(bytes, 0, rows).ok(),
                expected,
                "seed {seed}"
            );
        };
        check(&rows, true);

        // A previously verified overlap must never excuse a bad event.
        let at = bounds[1024];
        let (first, offset, text) = match (case / 2) % 8 {
            0 => (1025, Some(at - 1), "tail🦀"),
            1 => (1025, Some(at + 1), "tail🦀"),
            2 => (1025, Some(bounds[1023]), "tail🦀"),
            3 => (1025, Some(usize::MAX), "tail🦀"),
            4 => (1025, None, "tail"),
            5 => (1024, None, "tail🦀"),
            6 => (1026, None, "tail🦀"),
            _ => (usize::MAX, None, "tail🦀"),
        };
        rows.push(OneIndexed::new(first).unwrap(), offset, text, false)
            .unwrap();
        check(&rows, false);
    }
}

#[test]
fn only_whole_valid_text_is_accepted_even_after_the_last_match() {
    let mut pending = Pending::default();
    pending
        .push(OneIndexed::MIN, Some(0), "ok\n", true)
        .unwrap();
    for suffix in [b"abc\0".as_slice(), b"\xf0\x9f", b"\xff", b"ab\xc0\x80"] {
        let mut bytes = b"ok\n".to_vec();
        bytes.extend_from_slice(suffix);
        assert!(verified::<1>(bytes.as_slice(), 0, &pending).is_err());
        assert!(verified::<4>(bytes.as_slice(), 10, &pending).is_err());
    }
}
