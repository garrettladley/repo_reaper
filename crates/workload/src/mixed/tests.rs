use std::{collections::BTreeSet, path::Path};

use serde_json::Value;

use super::*;

fn prepare(root: &Path) -> Vec<Value> {
    (0..3)
        .map(|group| {
            let dir = root.join(format!("input-{group}"));
            fs::create_dir(&dir).unwrap();
            let mut bytes = 0;
            for i in 0..5 {
                let text = format!(
                    "pub fn parseOrder{group}_{i}() {{\r\n\
                     send(\"missing order field {group} {i}\")\n\
                     call(parseOrder{group}_0) // missing order field {group} 0\n}}\n"
                );
                fs::write(dir.join(format!("part-{i}.unknown")), &text).unwrap();
                bytes += text.len();
            }
            json!({"name":format!("org/project-{group}"),"root":dir,"files":5,"bytes":bytes,"base":"r"})
        })
        .collect()
}

fn build(folder: &Path, name: &str, sources: &[Value], count: usize, seed: u64) -> Result<Fixture> {
    let dir = folder.join(name);
    fs::create_dir(&dir)?;
    let input = dir.join("input.json");
    fs::write(&input, serde_json::to_vec(sources)?)?;
    Ok(generate(&dir, &input, count, seed)?.0)
}

fn paths(root: &Path) -> BTreeSet<PathBuf> {
    let mut result = BTreeSet::new();
    for dir in fs::read_dir(root.join("org")).unwrap() {
        for item in fs::read_dir(dir.unwrap().path()).unwrap() {
            result.insert(item.unwrap().path().strip_prefix(root).unwrap().to_owned());
        }
    }
    result
}

#[test]
fn repeated_seeds_are_order_independent_and_larger_sizes_are_nested() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let mut sources = prepare(root);
    let a = build(root, "a", &sources, 6, 42).unwrap();
    sources.reverse();
    let b = build(root, "b", &sources, 6, 42).unwrap();
    assert_eq!(a.examples, b.examples);
    assert_eq!(
        fs::read(root.join("a/mix.json")).unwrap(),
        fs::read(root.join("b/mix.json")).unwrap()
    );
    let smaller = paths(&root.join("a/tree"));
    assert_eq!(smaller.len(), 6);
    for n in 0..3 {
        let prefix = format!("org/project-{n}");
        assert_eq!(smaller.iter().filter(|p| p.starts_with(&prefix)).count(), 2);
    }
    build(root, "large", &sources, 13, 42).unwrap();
    assert!(smaller.is_subset(&paths(&root.join("large/tree"))));
    build(root, "other", &sources, 6, 43).unwrap();
    assert_ne!(smaller, paths(&root.join("other/tree")));
}

#[test]
fn every_label_agrees_with_an_independent_line_scan() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let fixture = build(root, "test", &prepare(root), usize::MAX, 37).unwrap();
    let tree = root.join("test/tree");
    let all = paths(&tree);
    let mut queries = BTreeSet::new();
    for query in &fixture.examples {
        let raw = query["query"].as_str().unwrap();
        assert!(queries.insert(raw));
        let needle = raw.trim_matches('"');
        let mut expected = BTreeSet::new();
        for path in &all {
            let text = fs::read_to_string(tree.join(path)).unwrap();
            for (i, line) in text.lines().enumerate() {
                let matches = if raw.starts_with('"') {
                    line.contains(needle)
                } else {
                    line.split(|c: char| !c.is_alphanumeric() && c != '_')
                        .any(|term| term == needle)
                };
                if matches {
                    expected.insert((path.clone(), i + 1));
                }
            }
        }
        let mut actual = BTreeSet::new();
        for hit in query["results"].as_array().unwrap() {
            for row in hit["evidence"].as_array().unwrap() {
                assert_eq!(row["start_line"], row["end_line"]);
                assert_eq!(row["snippet"], needle);
                assert!(actual.insert((
                    PathBuf::from(hit["path"].as_str().unwrap()),
                    row["start_line"].as_u64().unwrap() as usize
                )));
            }
        }
        assert_eq!(actual, expected);
    }
    assert_eq!(queries.len(), 15);
}

#[test]
fn rejects_escaped_duplicate_changed_or_insufficient_sources() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let mut sources = prepare(root);
    assert!(build(root, "too-many", &sources, 16, 1).is_err());
    sources[0]["name"] = json!("../escape");
    assert!(build(root, "bad", &sources, 6, 1).is_err());
    sources[0]["name"] = json!("org/project-1");
    assert!(build(root, "duplicate", &sources, 6, 1).is_err());
    sources[0]["name"] = json!("test/unique");
    sources[0]["bytes"] = json!(1);
    assert!(build(root, "changed", &sources, 6, 1).is_err());
}
