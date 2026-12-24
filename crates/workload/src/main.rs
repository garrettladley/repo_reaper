use std::{env, error::Error, fs, path::PathBuf};

use repo_reaper_workload::{SCALES, SEED, generate};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let destination = PathBuf::from(
        args.next()
            .ok_or("usage: repo-reaper-workload DIR SCALE [SEED]")?,
    );
    let scale = args.next().ok_or("missing scale")?;
    let (_, count) = SCALES
        .iter()
        .find(|(name, _)| *name == scale)
        .ok_or("expected micro, small, medium, large or xl")?;
    let seed = args
        .next()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(SEED);
    if args.next().is_some() {
        return Err("unexpected arguments".into());
    }
    fs::create_dir(&destination)?;
    let root = destination.join("tree");
    let fixture = generate(&root, *count, seed)?;
    let labels = serde_json::json!({
        "local_root": root.canonicalize()?,
        "examples": fixture.examples,
    });
    fs::write(
        destination.join("eval.json"),
        serde_json::to_vec_pretty(&labels)?,
    )?;
    println!("{scale} seed={seed} files={count} bytes={}", fixture.bytes);
    Ok(())
}
