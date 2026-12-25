use std::{
    collections::HashSet,
    path::{Component, Path},
};

use repo_reaper_one_indexed::OneIndexed;

use super::*;

fn valid_files(files: &[File], budget: usize) {
    let mut names = HashSet::new();
    assert_eq!(files.iter().map(|f| f.content.len()).sum::<usize>(), budget);
    for file in files {
        assert!(names.insert(&file.path));
        assert!(
            Path::new(&file.path)
                .components()
                .all(|p| matches!(p, Component::Normal(_)))
        );
        assert!(!file.content.is_empty());
    }
}

fn check(case: &Case, budget: usize) {
    valid_files(&case.files, budget);
    assert!((1..=MAX_QUERY_BYTES).contains(&case.query.len()));
    assert!((1..=MAX_QUERY_BYTES).contains(&case.regex.len()));
    assert!(!case.literal.is_empty());
    assert_eq!(case.kind == "missing", case.targets.is_empty());
    // Search every file with a byte oracle, including unlabelled distractors.
    let mut hits = case.hits();
    let mut targets = Vec::new();
    for (i, file) in case.files.iter().enumerate() {
        let mut skip = 0;
        for (offset, window) in file
            .content
            .as_bytes()
            .windows(case.literal.len())
            .enumerate()
        {
            if skip <= offset && window == case.literal.as_bytes() {
                if targets.last() != Some(&i) {
                    targets.push(i);
                }
                assert_eq!(hits.next(), Some((i, offset)));
                skip = offset + window.len();
            }
        }
    }
    assert_eq!(case.targets, targets);
    assert_eq!(hits.next(), None);
    if case.kind == "boundary" {
        let (_, at) = case.hits().next().unwrap();
        let cut = at + case.literal.find(|c: char| !c.is_ascii()).unwrap() + 1;
        assert!(cut.is_power_of_two());
        assert!(!case.files[0].content.is_char_boundary(cut));
    }
}

fn word(line: &str, symbol: &str) -> bool {
    line.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .any(|part| part == symbol)
}

fn quoted<'a>(line: &'a str, value: &str) -> Option<&'a str> {
    line.match_indices(value).find_map(|(at, _)| {
        let before = &line[..at];
        let quote = before.chars().next_back()?;
        (matches!(quote, '\'' | '"') && line[at + value.len()..].starts_with(quote))
            .then_some(before)
    })
}

// Independent line oracle. Resolve a name in the reported profile, then
// identify the obsolete values directly in the visible declarations.
// Paths, generated file labels and the order of roles are not consulted.
fn expected_fixes(task: &AgentTask) -> Vec<FixSpan> {
    let old: &[&str] = match task.kind {
        "paging" => &["inclusive"],
        "timeout" => &["seconds", "timeout"],
        "unicode" => &["raw"],
        "retry" => &["attempts=1"],
        "empty-list" => &["null", "items"],
        "timestamp" => &["local"],
        "compatibility" => &["v2_only", "recordId"],
        "ordering" => &["priority"],
        "escaping" => &["raw", "path"],
        _ => unreachable!(),
    };
    let api = &task.steps[1].query;
    let test = format!("test_{api}");
    let check = task
        .files
        .iter()
        .flat_map(|f| f.content.lines())
        .find(|line| word(line, &test))
        .unwrap();
    let profile = DOMAINS.iter().find(|p| quoted(check, p).is_some()).unwrap();
    assert!(word(&task.issue, profile));
    let resolve = |name: &str| {
        let mut found = None;
        for (file, source) in task.files.iter().enumerate() {
            for (i, line) in source.content.lines().enumerate() {
                if quoted(line, profile).is_some_and(|left| {
                    // "retry" can also be a field value in a different profile.
                    word(left, name) && !DOMAINS.iter().any(|d| quoted(left, d).is_some())
                }) {
                    // Even a first-match-only scan can discover this binding.
                    assert!(found.is_none(), "ambiguous {name} in {profile}");
                    assert!(!source.content.lines().take(i).any(|s| s.contains(name)));
                    found = Some((file, OneIndexed::from_zero_indexed(i), line));
                }
            }
        }
        found.unwrap_or_else(|| panic!("unresolved {name} in {profile}"))
    };
    let entry = resolve(api).2;
    if matches!(task.language, "sql" | "postgresql") {
        assert!(entry.starts_with("CREATE VIEW "));
        assert!(check.starts_with("CREATE VIEW "));
    }
    let mut visible = vec![entry];
    let mut visited = HashSet::new();
    let mut fixes = Vec::new();
    for step in &task.steps[4..] {
        assert!(!step.requires.is_empty());
        for symbol in &step.requires {
            assert!(!task.issue.contains(symbol));
            assert!(step.query.contains(symbol));
            assert!(
                visible.iter().any(|line| word(line, symbol)),
                "unseen {symbol}"
            );
        }
        for symbol in &step.requires {
            if !visited.insert(symbol) {
                continue;
            }
            let (file, line, text) = resolve(symbol);
            visible.push(text);
            if old.iter().any(|value| quoted(text, value).is_some()) {
                fixes.push(FixSpan {
                    file,
                    start: line,
                    end: line,
                });
            }
        }
    }
    fixes.sort_unstable_by_key(|s| (s.file, s.start));
    fixes
}

fn check_task(task: &AgentTask, budget: usize) {
    valid_files(&task.files, budget);
    assert_eq!(task.steps.len(), 8);
    assert_eq!(task.steps[0].query, task.issue);
    assert_eq!(task.steps[0].mode, "ranked");
    assert!(task.steps.iter().all(|s| {
        (1..=MAX_QUERY_BYTES).contains(&s.query.len())
            && matches!(s.mode, "ranked" | "regex" | "literal")
    }));
    assert!(task.steps[..4].iter().all(|s| s.requires.is_empty()));
    // Removing regex word boundaries leaves only identifier tokens from
    // the public report or the explicitly listed discoveries.
    for step in &task.steps[1..] {
        let query = step.query.replace(r"\b", " ");
        for token in query.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
            if !token.is_empty() {
                assert!(
                    word(&task.issue, token) || step.requires.iter().any(|s| s == token),
                    "ungrounded token {token} in {:?}",
                    step.query
                );
            }
        }
    }
    assert!(task.issue.contains(&task.steps[1].query));
    assert!(task.issue.contains(&task.steps[3].query));
    assert_eq!(task.steps[3].mode, "literal");
    assert!(
        task.files
            .iter()
            .all(|f| !f.content.contains(&task.steps[3].query))
    );
    let expected = expected_fixes(task);
    assert_eq!(task.fixes, expected);
    let mut targets: Vec<_> = expected.iter().map(|s| s.file).collect();
    targets.dedup();
    assert!(!targets.is_empty());
    assert_eq!(task.targets, targets);
    for index in targets {
        assert!(
            task.steps
                .iter()
                .all(|s| !s.query.contains(&task.files[index].path))
        );
    }
}

#[test]
fn balanced_cycles_and_budget_invariants() {
    let seed = u64::MAX;
    let mut pairs = HashSet::new();
    let mut sources = HashSet::new();
    for id in 0..(KINDS.len() * LANGUAGES.len()) as u64 {
        let case = generate(seed, id, MIN_BYTES);
        assert!(pairs.insert((case.kind, case.language)));
        let bigger = generate(seed, id, 4097);
        assert_eq!((case.kind, case.language), (bigger.kind, bigger.language));
        assert!(sources.insert(blake3::hash(case.files[0].content.as_bytes())));
        check(&case, MIN_BYTES);
        check(&bigger, 4097);
    }
    pairs.clear();
    let mut layouts = HashSet::new();
    for id in 0..(TASK_KINDS.len() * LANGUAGES.len()) as u64 {
        let task = agent_task(seed, id, MIN_BYTES);
        assert!(pairs.insert((task.kind, task.language)));
        layouts.insert(task.issue.lines().count());
        let bigger = agent_task(seed, id, 8193);
        assert_eq!((task.kind, task.language), (bigger.kind, bigger.language));
        assert_eq!(task.steps[1], bigger.steps[1]);
        assert_eq!(task.steps[3], bigger.steps[3]);
        check_task(&task, MIN_BYTES);
        check_task(&bigger, 8193);
    }
    assert!(layouts.len() >= 5);
}

#[test]
fn agent_paths_share_directories_names_and_sizes_with_distractors() {
    let mut missed = 0;
    let mut mixed = 0;
    for id in 0..128 {
        let task = agent_task(crate::SEED, id, 16 * 1024);
        // Deliberately generous path-only control: even if the query "src lib"
        // could return every matching path, some fixes must be out of reach.
        let matches = |file: &File| file.path.starts_with("src/") || file.path.starts_with("lib/");
        assert!(task.files.iter().filter(|f| matches(f)).count() > 10);
        if task.targets.iter().any(|&i| !matches(&task.files[i])) {
            missed += 1;
        }
        for &i in &task.targets {
            let file = &task.files[i];
            let parent = file.path.rsplit_once('/').unwrap().0;
            if task.files.iter().enumerate().any(|(j, other)| {
                !task.targets.contains(&j) && other.path.rsplit_once('/').unwrap().0 == parent
            }) {
                mixed += 1;
                break;
            }
        }
        // Conflicting definitions from sibling deployments, in addition
        // to the actual definition and the caller's reference.
        for symbol in &task.steps.last().unwrap().requires {
            let mentions = task
                .files
                .iter()
                .flat_map(|f| f.content.lines())
                .filter(|s| word(s, symbol))
                .count();
            assert!(mentions >= 3);
        }
        let lengths: HashSet<_> = task.files.iter().map(|f| f.content.len()).collect();
        assert!(lengths.len() >= 4);
    }
    assert!(missed > 16);
    assert!(mixed > 110);
}

#[test]
fn agent_discovers_varied_graphs_and_distinct_hunks() {
    let mut shapes = HashSet::new();
    let mut modes = HashSet::new();
    let mut apis = HashSet::new();
    let mut sizes = HashSet::new();
    let mut api_in_target = HashSet::new();
    let mut several_hunks = false;
    for id in 0..(TASK_KINDS.len() * LANGUAGES.len()) as u64 {
        let task = agent_task(crate::SEED, id, 16 * 1024);
        check_task(&task, 16 * 1024);
        let mut names = vec![&task.steps[1].query];
        for name in task.steps.iter().flat_map(|s| &s.requires) {
            if !names.contains(&name) {
                names.push(name);
            }
        }
        let mut parents = Vec::new();
        for (i, name) in names.iter().enumerate().skip(1) {
            let parent = names[..i].iter().position(|caller| {
                task.files
                    .iter()
                    .flat_map(|f| f.content.lines())
                    .any(|line| word(line, caller) && word(line, name))
            });
            parents.push(parent.unwrap());
        }
        shapes.insert(parents);
        modes.insert(task.steps.iter().map(|s| s.mode).collect::<Vec<_>>());
        apis.insert(task.steps[1].query.clone());
        api_in_target.insert(
            task.targets
                .iter()
                .any(|&i| word(&task.files[i].content, &task.steps[1].query)),
        );
        sizes.insert(task.targets.len());
        several_hunks |= task.fixes.windows(2).any(|p| {
            p[0].file == p[1].file
                && p[0]
                    .end
                    .checked_add(1)
                    .is_some_and(|next| next < p[1].start)
        });
    }
    assert!(shapes.len() >= 8);
    assert!(modes.len() >= 8);
    assert!(apis.len() > 200);
    assert_eq!(api_in_target.len(), 2);
    assert!((1..=4).all(|n| sizes.contains(&n)));
    assert!(several_hunks);
}

#[test]
fn agent_budget_transitions_keep_complete_declarations() {
    for budget in [513, 1023, 1024, 2047, 2048, 8191, 8192, 131_073] {
        let task = agent_task(u64::MAX, u64::MAX, budget);
        check_task(&task, budget);
    }
    let task = agent_task(0, u64::MAX, MAX_BYTES);
    valid_files(&task.files, MAX_BYTES);
    assert!(task.steps.iter().all(|s| s.query.len() <= MAX_QUERY_BYTES));
}

#[test]
fn agent_line_oracle_rejects_an_in_bounds_wrong_line() {
    let mut task = agent_task(42, 1, 128 * 1024);
    let fix = &mut task.fixes[0];
    let last = OneIndexed::new(task.files[fix.file].content.lines().count()).unwrap();
    let other = if fix.start == OneIndexed::MIN {
        last
    } else {
        OneIndexed::MIN
    };
    assert_ne!(other, fix.start);
    fix.start = other;
    fix.end = other;
    assert_ne!(task.fixes, expected_fixes(&task));
}

#[test]
fn growth_cases_reach_the_intended_structures() {
    for id in 0..KINDS.len() as u64 {
        let case = generate(0, id, 1 << 18);
        assert_eq!(case.bytes(), 1 << 18);
        match case.kind {
            "long-identifier" | "many-phrases" | "trace" | "long-literal" => {
                assert!(case.query.len() > MAX_QUERY_BYTES - 128);
                if case.kind == "many-phrases" {
                    assert!(case.query.matches('"').count() > 2000);
                }
            }
            "comments" => assert!(case.files[0].content.matches("/*").count() > 1000),
            "dense" => assert!(case.hits().count() > 1000),
            "fanout" => assert!(case.targets.len() > 100),
            "skew" => assert!(case.files[0].content.len() > case.bytes() * 9 / 10),
            _ => {}
        }
    }
}

#[test]
fn sharded_replay_has_identical_bytes() {
    let digest = |id| {
        let value = (generate(1931, id, 2413), agent_task(1931, id, 2413));
        blake3::hash(&serde_json::to_vec(&value).unwrap())
    };
    let serial = (0..64).map(digest).collect::<Vec<_>>();
    for start in (0..7).rev() {
        for id in (start..64).step_by(7) {
            assert_eq!(serial[id], digest(id as u64));
        }
    }
}

quickcheck::quickcheck! {
    fn arbitrary_seed_and_size(seed: u64, id: u64, extra: u16) -> bool {
        let size = MIN_BYTES + usize::from(extra % 8192);
        check(&generate(seed, id, size), size);
        check_task(&agent_task(seed,id,size), size);
        true
    }
}
