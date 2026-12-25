//! Sample real, pre-filtered text without consulting the search index.
use std::{
    collections::{BTreeMap, HashSet},
    error::Error,
    fs,
    io::Write,
    path::{Path, PathBuf},
};

use repo_reaper_workload::Fixture;
use serde::Deserialize;
use serde_json::json;

mod oracle;
mod probes;
#[cfg(test)]
mod tests;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Deserialize)]
struct Source {
    name: String,
    root: PathBuf,
    base: String,
    files: usize,
    bytes: u64,
}

struct File {
    project: usize,
    relative: String,
    priority: u64,
}

fn key(seed: u64, value: &str) -> u64 {
    let mut hash = blake3::Hasher::new();
    hash.update(&seed.to_le_bytes()).update(value.as_bytes());
    u64::from_le_bytes(hash.finalize().as_bytes()[..8].try_into().unwrap())
}

fn inventory(project: usize, source: &Source, seed: u64) -> Result<Vec<File>> {
    let mut paths = Vec::new();
    let mut dirs = vec![source.root.clone()];
    let mut bytes = 0;
    while let Some(dir) = dirs.pop() {
        for item in fs::read_dir(dir)? {
            let item = item?;
            let kind = item.file_type()?;
            let path = item.path();
            if item.file_name().eq_ignore_ascii_case(".git") {
                return Err("expected a prepared tree without Git metadata".into());
            }
            if kind.is_dir() {
                dirs.push(path);
            } else if kind.is_file() {
                let relative = path
                    .strip_prefix(&source.root)?
                    .to_str()
                    .ok_or("non-UTF8 path")?;
                let relative = relative.replace(std::path::MAIN_SEPARATOR, "/");
                bytes += item.metadata()?.len();
                paths.push(File {
                    project,
                    priority: key(seed, &relative),
                    relative,
                });
            } else {
                return Err(format!("unsupported entry {}", path.display()).into());
            }
        }
    }
    if paths.len() != source.files || bytes != source.bytes {
        return Err(format!("source inventory changed for {}", source.name).into());
    }
    paths.sort_unstable_by(|a, b| {
        b.priority
            .cmp(&a.priority)
            .then_with(|| b.relative.cmp(&a.relative))
    });
    Ok(paths)
}

fn sample(sources: &[Source], count: usize, seed: u64) -> Result<Vec<File>> {
    let mut names = HashSet::new();
    let mut groups = Vec::new();
    for (i, source) in sources.iter().enumerate() {
        if source.name.split('/').count() != 2
            || source.name.split('/').any(|part| {
                matches!(part, "" | "." | "..")
                    || !part
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"_-.".contains(&b))
            })
            || !names.insert(source.name.to_ascii_lowercase())
        {
            return Err(format!("invalid or duplicate repository {}", source.name).into());
        }
        groups.push(inventory(i, source, key(seed, &source.name))?);
    }
    let mut files = Vec::new();
    // One file per active repository per round. A larger scale with the same
    // inputs extends the exact prefix selected for the preceding scale.
    while !groups.is_empty() && files.len() < count {
        for group in &mut groups {
            if let Some(file) = group.pop() {
                files.push(file);
                if files.len() == count {
                    break;
                }
            }
        }
        groups.retain(|group| !group.is_empty());
    }
    if files.is_empty() || (files.len() != count && count != usize::MAX) {
        return Err(format!("only {} files available for this scale", files.len()).into());
    }
    Ok(files)
}

pub fn generate(dest: &Path, manifest: &Path, count: usize, seed: u64) -> Result<(Fixture, usize)> {
    let mut sources: Vec<Source> = serde_json::from_slice(&fs::read(manifest)?)?;
    sources.sort_by_cached_key(|source| (key(seed, &source.name), source.name.clone()));
    let files = sample(&sources, count, seed)?;
    let root = dest.join("tree");
    fs::create_dir(&root)?;
    let mut bytes = 0;
    let mut probes = probes::Bank::new(seed);
    let mut paths = Vec::with_capacity(files.len());
    let mut counts = BTreeMap::new();
    let mut extensions = BTreeMap::new();
    let mut identity = blake3::Hasher::new();
    for file in files {
        let project = &sources[file.project];
        let name = format!("{}/{}", project.name, file.relative);
        let path = root.join(&name);
        let text = fs::read_to_string(project.root.join(&file.relative))?;
        if text.contains('\0') {
            return Err(format!("binary file {name}").into());
        }
        fs::create_dir_all(path.parent().unwrap())?;
        fs::File::create_new(&path)?.write_all(text.as_bytes())?;
        bytes += text.len() as u64;
        identity
            .update(name.as_bytes())
            .update(&[0])
            .update(text.as_bytes())
            .update(&[0]);
        probes.offer(file.priority, &text);
        *counts
            .entry((&project.name, &project.base))
            .or_insert(0usize) += 1;
        let ext = path
            .extension()
            .unwrap_or_default()
            .to_string_lossy()
            .to_lowercase();
        *extensions.entry(ext).or_insert(0usize) += 1;
        paths.push(name);
    }
    let files = paths.len();
    let probes = probes.finish();
    let examples = oracle::labels(&root, &paths, &probes, files.min(16_384))?;
    if examples.is_empty() {
        return Err("no sufficiently selective probes in this tree".into());
    }
    let projects = counts
        .into_iter()
        .map(|((name, base), files)| json!({"name":name,"base":base,"files":files}))
        .collect::<Vec<_>>();
    let stats = json!({
        "seed":seed, "files":files, "bytes":bytes, "projects":projects,
        "extensions":extensions, "tree_blake3":identity.finalize().to_hex().as_str(),
        "candidates":probes.len(), "queries":examples.len()
    });
    fs::write(dest.join("mix.json"), serde_json::to_vec_pretty(&stats)?)?;
    Ok((Fixture { bytes, examples }, files))
}
