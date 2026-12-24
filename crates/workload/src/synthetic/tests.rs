use std::{
    collections::HashSet,
    path::{Component, Path},
};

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

fn check_task(task: &AgentTask, budget: usize) {
    valid_files(&task.files, budget);
    assert_eq!(task.steps[0].query, task.issue);
    assert_eq!(task.steps[0].mode, "ranked");
    assert!(
        task.steps
            .iter()
            .all(|s| !s.query.is_empty() && s.query.len() <= MAX_QUERY_BYTES)
    );
    assert!(task.issue.contains(&task.steps[1].query));
    assert_eq!(task.steps[3].mode, "literal");
    assert!(
        task.files
            .iter()
            .all(|f| !f.content.contains(&task.steps[3].query))
    );
    assert!(
        task.files
            .iter()
            .any(|f| f.path == task.steps[2].query && f.content.contains(&task.steps[5].query))
    );
    assert!(!task.issue.contains(&task.steps[5].query));
    assert!((1..=2).contains(&task.targets.len()));
    assert!(
        task.targets
            .iter()
            .copied()
            .eq(task.fixes.iter().map(|s| s.file))
    );
    for fix in &task.fixes {
        let file = &task.files[fix.file];
        assert!(1 <= fix.start && fix.start <= fix.end && fix.end <= file.content.lines().count());
        assert!(task.steps.iter().all(|s| !s.query.contains(&file.path)));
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
        check_task(&task, MIN_BYTES);
        check_task(&bigger, 8193);
    }
    assert!(layouts.len() >= 5);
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
