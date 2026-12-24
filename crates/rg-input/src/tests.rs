use std::{fs, path::Path};

use serde_json::json;

use super::{Block, Scope, Span, coalesce, read};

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
                first_line: 1,
                start_byte: 0,
                content: "one\nλ\r\nthird\nfourth\n".into()
            },
            Block {
                first_line: 6,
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
            input.push(Span { lo,hi,matched });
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
        for span in coalesce(&mut input) {
            if previous.is_some_and(|p| p>=span.lo) || !span.matched {return false;}
            result[span.lo..span.hi].fill(true);
            previous = Some(span.hi);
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
            first_line: 1,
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
        use super::{Pending, Row, verified};

        let mut source = String::new();
        let mut merged = Pending::default();
        let mut separate = Pending::default();
        for (i, (selector, matched, explicit)) in events.into_iter().enumerate() {
            let mut value = ["a\n", "\r\n", "中文\nλ\r\n", "\n"][usize::from(selector % 4)];
            let mut first = 1 + source.lines().count();
            let mut offset = explicit.then_some(source.len());
            source.push_str(value);
            if let Some((row, fault)) = corrupt
                && usize::from(row % 16) == i
            {
                match fault % 6 {
                    0 => offset = Some(usize::MAX),
                    1 => offset = Some(source.len()),
                    2 => first = usize::MAX,
                    3 => first = 0,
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
        verified(&source, &merged).ok() == verified(&source, &separate).ok()
    }
}
