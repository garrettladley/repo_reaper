use std::{env, error::Error, fs, path::PathBuf};

use repo_reaper_workload::{SCALES, SEED, generate};

mod mixed;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let destination = PathBuf::from(
        args.next()
            .ok_or("usage: repo-reaper-workload DIR SCALE [SEED [--sources FILE]]")?,
    );
    let scale = args.next().ok_or("missing scale")?;
    let seed = args
        .next()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(SEED);
    let sources = match (args.next().as_deref(), args.next(), args.next()) {
        (Some("--sources"), Some(path), None) => Some(PathBuf::from(path)),
        (None, None, None) => None,
        _ => return Err("expected --sources FILE".into()),
    };
    let count = SCALES
        .iter()
        .find(|(name, _)| *name == scale)
        .map(|(_, n)| *n);
    let count = match (count, scale.as_str(), sources.is_some()) {
        (Some(n), _, _) => n,
        (None, "xxl", true) => 65_536,
        (None, "huge", true) => 131_072,
        (None, "all", true) => usize::MAX,
        _ => return Err("expected micro through xl, or xxl, huge, all with --sources".into()),
    };
    fs::create_dir(&destination)?;
    let root = destination.join("tree");
    let (fixture, files) = if let Some(manifest) = sources {
        mixed::generate(&destination, &manifest, count, seed)?
    } else {
        (generate(&root, count, seed)?, count)
    };
    let queries = fixture.examples.len();
    let labels = serde_json::json!({
        "local_root": root.canonicalize()?,
        "examples": fixture.examples,
    });
    fs::write(
        destination.join("eval.json"),
        serde_json::to_vec_pretty(&labels)?,
    )?;
    println!(
        "{scale} seed={seed} files={files} bytes={} queries={queries}",
        fixture.bytes
    );
    Ok(())
}
