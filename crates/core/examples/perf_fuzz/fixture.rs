use anyhow::{Result, ensure};
use repo_reaper_core::index::IndexMode;
use repo_reaper_workload::synthetic::{self, File, FixSpan};
use serde::{Deserialize, Serialize};

use crate::Options;

#[derive(Serialize, Deserialize)]
pub struct Step {
    pub mode: String,
    pub query: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub requires: Vec<String>,
}

/// Keep the input itself in replay artifacts. A change to the generator
/// must not change what a saved regression exercises.
#[derive(Serialize, Deserialize)]
pub struct Input {
    pub kind: String,
    pub language: String,
    pub files: Vec<File>,
    pub literal: String,
    pub regex: String,
    pub query: String,
    pub targets: Vec<usize>,
    pub steps: Vec<Step>,
    pub fixes: Vec<FixSpan>,
}

impl Input {
    pub fn generate(seed: u64, id: u64, budget: usize, agent: bool) -> Self {
        if agent {
            let task = synthetic::agent_task(seed, id, budget);
            let regex = task
                .steps
                .iter()
                .find(|step| step.mode == "regex")
                .map_or_else(|| regex::escape(&task.issue), |step| step.query.clone());
            Self {
                kind: task.kind.into(),
                language: task.language.into(),
                files: task.files,
                literal: String::new(),
                regex,
                query: task.issue,
                targets: task.targets,
                steps: task
                    .steps
                    .into_iter()
                    .map(|s| Step {
                        mode: s.mode.into(),
                        query: s.query,
                        requires: s.requires,
                    })
                    .collect(),
                fixes: task.fixes,
            }
        } else {
            let case = synthetic::generate(seed, id, budget);
            Self {
                kind: case.kind.into(),
                language: case.language.into(),
                files: case.files,
                literal: case.literal,
                regex: case.regex,
                query: case.query,
                targets: case.targets,
                steps: Vec::new(),
                fixes: Vec::new(),
            }
        }
    }

    pub fn validate(&self, agent: bool) -> Result<()> {
        ensure!(
            self.targets.iter().all(|&i| i < self.files.len()),
            "bad target index"
        );
        ensure!(
            self.targets.windows(2).all(|pair| pair[0] < pair[1]),
            "duplicate or unordered labels"
        );
        if agent {
            ensure!(
                !self.fixes.is_empty() && self.literal.is_empty(),
                "missing edit labels"
            );
            ensure!(
                self.steps.first().is_some_and(|s| s.mode == "ranked"
                    && s.query == self.query
                    && s.requires.is_empty()),
                "expected an issue-first replay"
            );
            ensure!(
                self.steps
                    .iter()
                    .all(|s| !s.query.is_empty() && s.requires.iter().all(|t| !t.is_empty())),
                "empty probe or dependency"
            );
            for fix in &self.fixes {
                ensure!(
                    self.targets.contains(&fix.file)
                        && fix.start > 0
                        && fix.end >= fix.start
                        && fix.end <= self.files[fix.file].content.lines().count(),
                    "invalid pre-fix line range"
                );
            }
            ensure!(
                self.targets
                    .iter()
                    .all(|&id| self.fixes.iter().any(|s| s.file == id)),
                "unlabeled target file"
            );
        } else {
            ensure!(
                !self.literal.is_empty() && self.fixes.is_empty() && self.steps.is_empty(),
                "invalid IR fixture"
            );
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
pub struct Pair {
    pub version: u8,
    pub seed: u64,
    pub id: u64,
    pub agent: bool,
    pub mode: IndexMode,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub deep: bool,
    pub k: u16,
    pub inputs: [Input; 2],
}

impl Pair {
    pub fn generate(opts: &Options, id: u64, agent: bool) -> Self {
        Self {
            version: 1,
            seed: opts.seed,
            id,
            agent,
            mode: if opts.fields {
                IndexMode::Ranked
            } else {
                IndexMode::Lexical
            },
            deep: opts.deep,
            k: opts.top_n,
            inputs: [opts.small, opts.large]
                .map(|bytes| Input::generate(opts.seed, id, bytes, agent)),
        }
    }
}
