use super::*;

fn options(dir: &Path) -> Options {
    let mut opts = Options::parse_from([
        "perf_fuzz",
        "--small",
        "512",
        "--large",
        "2048",
        "--check-only",
        "--save-all",
        "--deep",
        "--top-n",
        "2",
    ]);
    opts.out = dir.to_owned();
    opts
}

#[test]
fn saved_inputs_replay_both_suites_without_generator_state() -> Result<()> {
    let root = tempfile::tempdir()?;
    let opts = options(root.path());
    let config = Config::with_english_stop_words();
    for agent in [false, true] {
        let mut output = Vec::new();
        let pair = Pair::generate(&opts, 27, agent);
        assert!(!check(&opts, &pair, &config, &mut output)?);
        let report: Value = serde_json::from_slice(&output)?;
        assert_eq!(
            report["actions"].as_array().unwrap().len(),
            if agent { 8 } else { 0 }
        );
        assert_eq!(report["deep"], true);
        assert_eq!(report["literal_ranks"].is_null(), agent);
        let path = Path::new(report["capture"].as_str().unwrap());
        let again: Pair = serde_json::from_slice(&fs::read(path)?)?;
        let mut replay = options(root.path());
        replay.seed = 42;
        replay.deep = false;
        replay.top_n = 5;
        let mut observed = Vec::new();
        check(&replay, &again, &config, &mut observed)?;
        assert_eq!(observed, output);
    }
    let files = captures(root.path())?;
    assert_eq!(files.len(), 2);
    assert!(files.is_sorted());
    Ok(())
}

#[test]
fn invalid_labels_are_captured_even_when_save_all_is_disabled() -> Result<()> {
    let root = tempfile::tempdir()?;
    let mut opts = options(root.path());
    opts.save_all = false;
    let mut corrupt = Pair::generate(&opts, 1, true);
    corrupt.inputs[1].fixes[0].end = repo_reaper_core::OneIndexed::MAX;
    let error = check(
        &opts,
        &corrupt,
        &Config::with_english_stop_words(),
        &mut Vec::new(),
    )
    .unwrap_err();
    let files = captures(root.path())?;
    assert_eq!(files.len(), 1);
    assert!(error.to_string().contains(files[0].to_str().unwrap()));
    assert_eq!(fs::read(&files[0])?, serde_json::to_vec(&corrupt)?);
    assert!(
        save(
            root.path(),
            b"unrelated",
            files[0].file_stem().unwrap().to_str().unwrap()
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn differential_checks_cover_every_family_at_multiple_limits() -> Result<()> {
    let opts = options(Path::new("."));
    let config = Config::with_english_stop_words();
    for (agent, count) in [
        (false, repo_reaper_workload::synthetic::KINDS.len()),
        (true, repo_reaper_workload::synthetic::TASK_KINDS.len()),
    ] {
        for id in 0..count {
            let mut pair = Pair::generate(&opts, id as u64, agent);
            pair.k = if id % 2 == 0 { 1 } else { 10 };
            let (report, flagged) = pair.exercise(&opts, &config)?;
            assert!(!flagged);
            assert_eq!(report["id"], id);
            if agent {
                assert_eq!(report["actions"][0]["issued"], true);
                let mut recall = 0.;
                for action in report["actions"].as_array().unwrap() {
                    let current = action["cumulative_recall"].as_f64().unwrap();
                    assert!((recall..=1.0).contains(&current));
                    recall = current;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn unseen_dependencies_prevent_search_and_credit() -> Result<()> {
    let opts = options(Path::new("."));
    let mut pair = Pair::generate(&opts, 5, true);
    for input in &mut pair.inputs {
        input.steps[1].requires = vec!["UndisclosedName000000".into()];
    }
    let (report, _) = pair.exercise(&opts, &Config::with_english_stop_words())?;
    let first = &report["actions"][0];
    let skipped = &report["actions"][1];
    assert_eq!(skipped["issued"], false);
    assert_eq!(skipped["files"], 0);
    assert_eq!(skipped["cumulative_recall"], first["cumulative_recall"]);
    assert_eq!(
        skipped["cumulative_focus_recall"],
        first["cumulative_focus_recall"]
    );
    Ok(())
}
