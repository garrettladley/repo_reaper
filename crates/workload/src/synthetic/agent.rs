//! Synthetic issue localization. The visible input is the unmodified source
//! plus the report. A separate pass compares pre-fix and corrected statements
//! for labels. No generated code or command is executed.

use serde::{Deserialize, Serialize};

use super::{
    DOMAINS, File, LANGUAGES, MAX_BYTES, MIN_BYTES, OBJECTS, SYNTAX, Stream, Syntax, source,
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AgentTask {
    pub seed: u64,
    pub id: u64,
    pub kind: &'static str,
    pub language: &'static str,
    pub files: Vec<File>,
    pub issue: String,
    /// A fixed replay of simulated tool calls, not a transcript from a model.
    pub steps: Vec<Step>,
    /// Gold labels. Keep both fields out of every tool call.
    pub targets: Vec<usize>,
    pub fixes: Vec<FixSpan>,
}

impl AgentTask {
    pub fn bytes(&self) -> usize {
        self.files.iter().map(|file| file.content.len()).sum()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Step {
    /// One of "ranked", "literal" and "regex".
    pub mode: &'static str,
    pub query: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FixSpan {
    /// File index and one-based inclusive pre-fix line numbers.
    pub file: usize,
    pub start: usize,
    pub end: usize,
}

struct Defect {
    symptom: &'static str,
    policy: (&'static str, &'static str),
    adapter: (&'static str, &'static str),
}

macro_rules! defects {
    ($($name:literal, $symptom:literal, $policy:expr, $adapter:expr;)+) => {
        pub const TASK_KINDS: &[&str] = &[$($name,)+];
        const DEFECTS: &[Defect] = &[$(Defect {
            symptom: $symptom, policy: $policy, adapter: $adapter,
        },)+];
    }
}

defects! {
    "paging", "The next page repeats the last item from the preceding page",
        ("inclusive", "exclusive"), ("cursor", "cursor");
    "timeout", "A request with a 250 ms deadline waits several minutes after the SDK upgrade",
        ("seconds", "milliseconds"), ("timeout", "timeout_ms");
    "unicode", "Searching for café fails when the accent is a combining mark",
        ("raw", "NFC"), ("name", "name");
    "retry", "A temporary 503 consumes the entire retry budget on the first attempt",
        ("attempts=1", "attempts=3"), ("retry", "retry");
    "empty-list", "The new client rejects null when a successful response has no rows",
        ("null", "[]"), ("items", "results");
    "timestamp", "A record created near midnight falls into the previous UTC day",
        ("local", "UTC"), ("created_at", "created_at");
    "compatibility", "Old clients cannot read the renamed response field after the v2 migration",
        ("v2_only", "allow_v1"), ("recordId", "record_id");
    "ordering", "Two equal priorities change order between consecutive runs",
        ("priority", "priority,id"), ("sort", "sort");
    "escaping", "A slash in a path parameter changes which handler receives the request",
        ("raw", "percent_encode"), ("path", "encoded_path");
}

// The first two names are visible to a caller. The last two are the
// references exposed by the public dispatch declaration. No probe can see
// the private implementation paths or corrected statements.
struct Surface<'a> {
    api: &'a str,
    entry: &'a str,
    policy: &'a str,
    adapter: &'a str,
}

impl Surface<'_> {
    fn report(&self, symptom: &str, budget: usize, mut rng: Stream) -> String {
        use std::fmt::Write;
        let Self { api, entry, .. } = *self;
        let suite = rng.pick(&["integration", "contract", "smoke", "roundtrip"]);
        let environment = rng.pick(&["nightly", "production", "CI", "the staging cluster"]);
        let title = format!("{api} regression on {environment}");
        let diagnostic = rng.pick(&["assertion failed", "output mismatch", "unexpected result"]);
        let code = rng.index(9000) + 1000;
        match rng.index(7) {
            0 => format!("{api}: {symptom}"),
            1 => format!(
                "{title}\n{symptom}.\n\nReproduction\nRun {suite}::test_{api} twice with a fresh fixture."
            ),
            2 => format!(
                "## Summary\n\n{symptom}.\n\n### Steps to reproduce\n1. Start the service.\n\
                2. Invoke \x60{api}\x60.\n3. Compare the returned data to the previous release.\n\n\
                ### Test output\n\x60\x60\x60\n{suite}::test_{api} FAILED\n{diagnostic} E{code}\n\x60\x60\x60"
            ),
            3 => format!(
                "{title}\n{symptom}\n\nTraceback (most recent call last)\n    in test_{api}\n    \
                at {api} ({entry})\nAssertionError: {diagnostic}"
            ),
            4 => format!(
                "FAILED {suite}::test_{api}\n> assert {api}(payload) == expected\n\
                E   {diagnostic}\nE   {symptom}\nrerun with the default client"
            ),
            5 => format!(
                "Subject: {title}\n\nWhen I call {api} through the default client on {environment}, \
                the response differs from the last release. {symptom}. Running it outside the {suite} \
                suite reproduces the problem. There are no configuration changes. It works correctly \
                with the earlier build and the same input. The first visible frame is in {entry}. \
                Where is the behavior controlled?"
            ),
            _ => {
                let mut text =
                    format!("{title}\n{symptom}\n\nAttached worker logs\n\x60\x60\x60log\n");
                for i in 0..(budget / 128).clamp(8, 384) {
                    writeln!(&mut text, "worker={} request={:016x} {suite}::test_{api} {diagnostic} E{code} in {entry}",
                        i % 16, rng.next()).unwrap();
                }
                text.push_str("\x60\x60\x60");
                text
            }
        }
    }

    fn session(&self, issue: &str) -> Vec<Step> {
        let Self {
            api,
            entry,
            policy,
            adapter,
        } = *self;
        let step = |mode, query| Step { mode, query };
        let call = if issue.contains("assert ") {
            format!(r"\b{api}\b(?:\s*\()?")
        } else {
            format!(r"\b{api}\b")
        };
        vec![
            step("ranked", issue.to_owned()),
            step("literal", api.to_owned()),
            step("ranked", entry.to_owned()),
            step("literal", format!("{api}_impl")),
            step("regex", call),
            step("literal", policy.to_owned()),
            step("regex", format!(r"\b(?:{policy}|{adapter})\b")),
            step(
                "ranked",
                format!("{policy} {adapter}\n{}", issue.lines().next().unwrap()),
            ),
        ]
    }
}

struct Unit {
    path: String,
    before: String,
    after: String,
}

impl Unit {
    fn render(&self, width: usize, syntax: &Syntax, rng: &mut Stream) -> (File, usize) {
        let mut content = String::with_capacity(width + 192);
        let prefix = rng.index(width - self.before.len() - 1);
        if prefix > 0 {
            source::background(&mut content, prefix - 1, syntax, rng, "\n");
            content.push('\n');
        }
        let start = content.bytes().filter(|&c| c == b'\n').count() + 1;
        content.push_str(&self.before);
        content.push('\n');
        source::background(&mut content, width, syntax, rng, "\n");
        (
            File {
                path: self.path.clone(),
                content,
            },
            start,
        )
    }

    fn changed(&self, file: usize, line: usize) -> Option<FixSpan> {
        let mut changed = self
            .before
            .lines()
            .zip(self.after.lines())
            .enumerate()
            .filter_map(|(offset, (left, right))| (left != right).then_some(line + offset));
        let start = changed.next()?;
        Some(FixSpan {
            file,
            start,
            end: changed.last().unwrap_or(start),
        })
    }
}

/// Build a task with a user-visible entry point, two implementation units,
/// a failing test and additional dependencies. Only policy changes and the
/// adapter migrations they require are counted as fixes.
///
/// # Panics
///
/// The total UTF-8 source budget must be in [MIN_BYTES, MAX_BYTES].
pub fn agent_task(seed: u64, case_id: u64, budget: usize) -> AgentTask {
    assert!((MIN_BYTES..=MAX_BYTES).contains(&budget));
    let (family, language) = super::schedule(seed, case_id, TASK_KINDS.len());
    let kind = TASK_KINDS[family];
    let defect = &DEFECTS[family];
    let syntax = &SYNTAX[language];
    let ext = syntax.ext;
    let mut rng = Stream(seed ^ Stream(case_id).next());
    let area = rng.pick(&DOMAINS);
    let object = rng.pick(&OBJECTS);
    let api = format!(
        "{}_{object}",
        rng.pick(&["load", "get", "fetch", "sync", "resolve"])
    );
    let policy = format!(
        "{object}_{}",
        rng.pick(&["options", "defaults", "rules", "policy"])
    );
    let adapter = format!(
        "{area}_{}",
        rng.pick(&["encode", "adapt", "convert", "map"])
    );
    let dispatch = format!("{policy} via {adapter}");
    let entry = format!("src/{area}/routes.{ext}");
    let surface = Surface {
        api: &api,
        entry: &entry,
        policy: &policy,
        adapter: &adapter,
    };
    let issue = surface.report(defect.symptom, budget, Stream(rng.next()));
    let steps = surface.session(&issue);
    let mut units = Vec::new();
    let mut add = |path, name: &str, (before, after): (&str, &str)| {
        let render = |value: &str| {
            let mut text = String::new();
            (syntax.emit)(&mut text, name, value);
            text
        };
        let (old, new) = (render(before), render(after));
        // Keep the visible statements even in a minimal reproducer.
        let (before, after) = if old.len().max(new.len()) > 124 {
            (
                format!("{name} = \"{before}\""),
                format!("{name} = \"{after}\""),
            )
        } else {
            (old, new)
        };
        units.push(Unit {
            path,
            before,
            after,
        });
    };
    add(entry, &api, (&dispatch, &dispatch));
    add(
        format!(
            "src/{area}/{}.{ext}",
            rng.pick(&["service", "models", "store"])
        ),
        &policy,
        defect.policy,
    );
    add(
        format!(
            "lib/{object}/{}.{ext}",
            rng.pick(&["transport", "client", "codec"])
        ),
        &adapter,
        defect.adapter,
    );
    let message = format!("{api} expected {} got {}", defect.policy.1, defect.policy.0);
    add(
        format!("tests/{area}/test_{object}.{ext}"),
        &format!("test_{api}"),
        (&message, &message),
    );
    let count = (budget / 1024).clamp(4, 512);
    for i in 4..count {
        let topic = rng.pick(&[&api, &policy, &adapter]);
        let name = format!("{topic}_{i}");
        let message = rng.pick(&[&api, &policy, &adapter]);
        add(
            format!("pkg/{}/v{i}/{object}.{ext}", rng.pick(&DOMAINS)),
            &name,
            (message, message),
        );
    }
    for i in (1..count).rev() {
        units.swap(i, rng.index(i + 1));
    }
    let mut files = Vec::with_capacity(count);
    let mut fixes = Vec::new();
    for (i, unit) in units.iter().enumerate() {
        let width = budget / count + usize::from(i < budget % count);
        let (file, start) = unit.render(width, syntax, &mut rng);
        files.push(file);
        fixes.extend(unit.changed(i, start));
    }
    AgentTask {
        seed,
        id: case_id,
        kind,
        language: LANGUAGES[language],
        files,
        issue,
        steps,
        targets: fixes.iter().map(|span| span.file).collect(),
        fixes,
    }
}
