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
