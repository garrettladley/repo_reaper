//! Issue localization over source excerpts. A report names a public operation
//! and a deployment profile. Follow-up searches traverse its bindings. Only
//! after constructing the searches do we render the pre/post change pairs.

use repo_reaper_one_indexed::OneIndexed;
use serde::{Deserialize, Serialize};

use super::{DOMAINS, File, LANGUAGES, MAX_BYTES, MIN_BYTES, OBJECTS, Stream};

mod session;
mod tree;

/// A bug report, the searches that investigate it and the lines to fix.
///
/// ```
/// use repo_reaper_workload::synthetic::{MIN_BYTES, agent_task};
///
/// let task = agent_task(0, 0, MIN_BYTES);
///
/// // The replay opens with the whole report, then the operation it names.
/// assert_eq!(task.steps[0].query, task.issue);
/// assert!(task.issue.contains(&task.steps[1].query));
///
/// let mut fixed: Vec<_> = task.fixes.iter().map(|fix| fix.file).collect();
/// fixed.dedup();
/// assert_eq!(task.targets, fixed);
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AgentTask {
    /// The seed passed to [`agent_task`].
    pub seed: u64,
    /// The case ID passed to [`agent_task`].
    pub id: u64,
    /// Defect family, one of [`TASK_KINDS`].
    pub kind: &'static str,
    /// Main language, one of [`LANGUAGES`]. Supporting files may use other formats.
    pub language: &'static str,
    /// Pre-fix sources whose contents add up to the exact byte budget.
    pub files: Vec<File>,
    /// Bug report text. It names the public operation and profile, but no file paths.
    pub issue: String,
    /// A fixed sequence of simulated searches, to run in order.
    /// There are eight, and the first four need only the issue text.
    pub steps: Vec<Step>,
    /// Distinct, sorted file indices. A file may need several separate edits.
    pub targets: Vec<usize>,
    /// Lines that must change, ordered by file index and then line.
    pub fixes: Vec<FixSpan>,
}

impl AgentTask {
    /// Returns the total UTF-8 length of the file contents, excluding paths and the issue.
    ///
    /// ```
    /// use repo_reaper_workload::synthetic::agent_task;
    ///
    /// assert_eq!(agent_task(0, 0, 600).bytes(), 600);
    /// ```
    pub fn bytes(&self) -> usize {
        self.files.iter().map(|file| file.content.len()).sum()
    }
}

/// One simulated search in an [`AgentTask`].
///
/// ```
/// use repo_reaper_workload::synthetic::{MIN_BYTES, agent_task};
///
/// let task = agent_task(0, 0, MIN_BYTES);
/// assert_eq!(task.steps[0].mode, "ranked");
/// assert!(task.steps[0].requires.is_empty());
///
/// // Later steps search for a symbol that the issue does not reveal.
/// let step = &task.steps[4];
/// assert!(step.query.contains(&step.requires[0]));
/// assert!(!task.issue.contains(&step.requires[0]));
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Step {
    /// One of "ranked", "literal" and "regex".
    pub mode: &'static str,
    /// Search text in the syntax of `mode`.
    pub query: String,
    /// Literal symbols that must have appeared in earlier visible results.
    /// A probe derived entirely from the issue has no prerequisites.
    pub requires: Vec<String>,
}

/// A range of lines that a correct fix must change.
///
/// ```
/// use repo_reaper_workload::synthetic::{MIN_BYTES, TASK_KINDS, agent_task};
///
/// let task = (0..TASK_KINDS.len() as u64)
///     .map(|id| agent_task(0, id, MIN_BYTES))
///     .find(|task| task.kind == "retry")
///     .unwrap();
///
/// let fix = &task.fixes[0];
/// let line = task.files[fix.file].content.lines().nth(fix.start.to_zero_indexed()).unwrap();
/// assert_eq!(fix.start, fix.end);
/// assert!(line.contains("attempts=1"));
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FixSpan {
    /// Index into [`AgentTask::files`].
    pub file: usize,
    /// First pre-fix line.
    pub start: OneIndexed,
    /// Last pre-fix line, inclusive.
    pub end: OneIndexed,
}

#[derive(Clone, Copy)]
struct Setting {
    operation: &'static str,
    before: &'static str,
    after: &'static str,
    alternate: &'static str,
}

struct Defect {
    symptom: &'static str,
    example: &'static str,
    check: &'static str,
    policy: Setting,
    adapter: Setting,
}

macro_rules! defects {
    ($($name:literal, $symptom:literal, $example:literal, $check:literal,
       ($($policy:literal),+), ($($adapter:literal),+);)+) => {
        /// Defect families that [`agent_task`] cycles through, as used in [`AgentTask::kind`].
        pub const TASK_KINDS: &[&str] = &[$($name,)+];
        const DEFECTS: &[Defect] = &[$(Defect {
            symptom: $symptom, example: $example, check: $check,
            policy: defects!(@setting $($policy),+),
            adapter: defects!(@setting $($adapter),+),
        },)+];
    };
    (@setting $operation:literal, $before:literal, $after:literal, $alternate:literal) => {
        Setting { operation: $operation, before: $before, after: $after, alternate: $alternate }
    };
}

defects! {
    "paging", "The next page repeats the last item from the preceding page",
        "With a page size of two I get [1, 2] then [2, 3]", "uniquePages",
        ("boundary", "inclusive", "exclusive", "offset"), ("token", "cursor", "cursor", "start");
    "timeout", "A request with a 250 ms deadline waits several minutes after the SDK upgrade",
        "A slow endpoint still has an open connection after four minutes", "boundedWait",
        ("duration", "seconds", "milliseconds", "ticks"), ("field", "timeout", "timeout_ms", "ttl");
    "unicode", "Searching for café fails when the accent is a combining mark",
        "I can paste cafe\u{301} into the filter but only café finds the row", "sameResults",
        ("normalize", "raw", "NFC", "NFD"), ("column", "name", "name", "title");
    "retry", "A temporary 503 consumes the entire retry budget on the first attempt",
        "The server recovers on the second call but we never send it", "recovers",
        ("backoff", "attempts=1", "attempts=3", "attempts=5"), ("field", "retry", "retry", "limit");
    "empty-list", "The new client rejects null when a successful response has no rows",
        "The decoder fails on an empty page even though the status is 200", "emptyPage",
        ("empty", "null", "[]", "omit"), ("field", "items", "results", "data");
    "timestamp", "A record created near midnight falls into the previous day",
        "The same 00:05Z event lands in different buckets on two workers", "sameDay",
        ("zone", "local", "UTC", "GMT"), ("column", "created_at", "created_at", "time");
    "compatibility", "Old clients cannot read the renamed response field after the v2 migration",
        "Android still gets a 200 but every item has a missing identifier", "oldClient",
        ("schema", "v2_only", "allow_v1", "v1_only"), ("field", "recordId", "record_id", "id");
    "ordering", "Two equal priorities change order between consecutive runs",
        "Refreshing the view swaps A and B even when neither row changed", "stableOrder",
        ("orderBy", "priority", "priority,id", "created"), ("field", "sort", "sort", "order");
    "escaping", "A slash in a path parameter changes which handler receives the request",
        "Using a/b as the ID sends the request to a child route and returns 404", "oneSegment",
        ("escape", "raw", "percent_encode", "base64"), ("field", "path", "encoded_path", "url");
}

fn shuffle<T>(items: &mut [T], rng: &mut Stream) {
    for i in (1..items.len()).rev() {
        items.swap(i, rng.index(i + 1));
    }
}

// A binding is identified by (profile, name). Other profiles can legitimately
// define the same name with different behavior. Keep references on the same
// line as the caller so even a one-line scan can expose the next probe.
#[derive(Clone)]
struct Binding {
    profile: &'static str,
    name: String,
    operation: &'static str,
    value: Option<(&'static str, &'static str)>,
    inputs: Vec<String>,
}

impl Binding {
    fn new(profile: &'static str, name: String, operation: &'static str) -> Self {
        Self {
            profile,
            name,
            operation,
            value: None,
            inputs: Vec::new(),
        }
    }

    fn setting(profile: &'static str, name: String, setting: Setting) -> Self {
        Self {
            value: Some((setting.before, setting.after)),
            ..Self::new(profile, name, setting.operation)
        }
    }
}

const PARTS: [&str; 12] = [
    "rules", "options", "mapper", "codec", "defaults", "reader", "writer", "fields", "format",
    "params", "settings", "wire",
];

fn identifier(words: &[&str], language: &str) -> String {
    let upper = matches!(language, "go" | "csharp");
    if !upper
        && !matches!(
            language,
            "javascript"
                | "typescript"
                | "tsx"
                | "java"
                | "kotlin"
                | "swift"
                | "scala"
                | "dart"
                | "haskell"
                | "vue"
        )
    {
        return words.join("_");
    }
    let mut name = String::new();
    for word in words {
        let at = name.len();
        name.push_str(word);
        if at != 0 || upper {
            name[at..=at].make_ascii_uppercase();
        }
    }
    name
}

// Parent indices in discovery order, with the entry point at index zero.
// Paths include fan-out, chains, shared prefixes and independently wrapped
// branches. The last two leaves of the widest trees can be probed together.
const SHAPES: &[&[usize]] = &[
    &[0, 0],
    &[0, 1],
    &[0, 1, 1],
    &[0, 0, 1],
    &[0, 1, 2],
    &[0, 0, 1, 2],
    &[0, 1, 2, 2],
    &[0, 1, 1, 2],
    &[0, 1, 1, 2, 3],
    &[0, 0, 1, 2, 3],
];

struct Graph {
    nodes: Vec<Binding>,
    test: Binding,
}

impl Graph {
    fn build(defect: &Defect, language: &str, budget: usize, rng: &mut Stream) -> Self {
        let profile = rng.pick(&DOMAINS);
        let object = rng.pick(&OBJECTS);
        let verb = rng.pick(&[
            "get", "fetch", "list", "read", "sync", "export", "find", "query", "pull", "load",
        ]);
        let variant = rng.pick(&[
            profile, "active", "batch", "remote", "recent", "next", "all",
        ]);
        let api = if rng.index(4) == 0 {
            identifier(&[verb, object], language)
        } else {
            identifier(&[verb, variant, object], language)
        };
        let mut test = Binding::new(profile, format!("test_{api}"), defect.check);
        test.inputs.push(api.clone());
        let entry = rng.pick(&["route", "compose", "pipeline", "dispatch", "handle"]);
        let mut nodes = vec![Binding::new(profile, api, entry)];
        let shapes = match budget {
            ..1024 => &SHAPES[..2],
            1024..8192 => &SHAPES[..5],
            _ => SHAPES,
        };
        let parents = rng.pick(shapes);
        let mut parts = PARTS;
        shuffle(&mut parts, rng);
        // Some migrations must change defaults at multiple boundaries. Other
        // intermediaries simply delegate. Permute the settings independently
        // of names and of the order in which the graph is explored.
        let mut settings = vec![defect.policy, defect.adapter];
        let mut layers = ["fallback", "persist", "validate"];
        shuffle(&mut layers, rng);
        for &operation in &layers[..parents.len() - 2] {
            if rng.index(3) != 0 {
                settings.push(Setting {
                    operation,
                    ..defect.policy
                });
            }
        }
        shuffle(&mut settings, rng);
        for (i, &parent) in parents.iter().enumerate() {
            let other = rng.pick(&OBJECTS);
            let name = identifier(&[rng.pick(&[profile, object, other]), parts[i]], language);
            nodes[parent].inputs.push(name.clone());
            let node = if parents.len() - i > settings.len() {
                let op = rng.pick(&["wrap", "delegate", "apply", "forward"]);
                Binding::new(profile, name, op)
            } else {
                Binding::setting(profile, name, settings.pop().unwrap())
            };
            nodes.push(node);
        }
        Self { nodes, test }
    }

    fn distractors(
        &self,
        count: usize,
        defect: &Defect,
        language: &str,
        budget: usize,
        rng: &mut Stream,
    ) -> Vec<Binding> {
        let active = self.nodes[0].profile;
        let mut profiles = DOMAINS;
        let at = profiles.iter().position(|&s| s == active).unwrap();
        profiles.swap(0, at);
        let others = &mut profiles[1..];
        shuffle(others, rng);
        let mut replicas = 0;
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            // Sibling deployments can use the very same symbols with
            // conflicting settings. Other operations use the same generator
            // and may share the active profile, but never its exact bindings.
            let (mut group, profile) =
                if replicas == 0 || (replicas < others.len() && rng.index(3) == 0) {
                    let profile = others[replicas];
                    replicas += 1;
                    (self.nodes.clone(), profile)
                } else {
                    let group = Self::build(defect, language, budget, rng).nodes;
                    let overlaps = group
                        .iter()
                        .any(|a| self.nodes.iter().any(|b| a.name == b.name));
                    let profile = if !overlaps && rng.index(2) == 0 {
                        active
                    } else {
                        rng.pick(others)
                    };
                    (group, profile)
                };
            // Fill dependencies first so a partial group has no dangling edges.
            while let Some(mut node) = group.pop() {
                node.profile = profile;
                if let Some((old, _)) = node.value {
                    let setting = if node.operation == defect.adapter.operation {
                        defect.adapter
                    } else {
                        defect.policy
                    };
                    let value = if out.len() < 2 || rng.index(2) == 0 {
                        setting.alternate
                    } else {
                        old
                    };
                    node.value = Some((value, value));
                }
                out.push(node);
                if out.len() == count {
                    break;
                }
            }
        }
        out
    }
}

/// Build an issue, simulated probes and a source tree within an exact byte
/// budget. Only pre-fix excerpts are exposed. Generated code is never executed.
///
/// Consecutive IDs cycle through every entry of [`TASK_KINDS`] and [`LANGUAGES`].
/// A larger budget keeps the kind, language and named operation of the same ID.
///
/// # Panics
///
/// The total UTF-8 source budget must be in [MIN_BYTES, MAX_BYTES].
///
/// ```
/// use repo_reaper_workload::synthetic::{MIN_BYTES, agent_task};
///
/// let small = agent_task(9, 4, MIN_BYTES);
/// let large = agent_task(9, 4, 4 * MIN_BYTES);
///
/// assert_eq!((small.bytes(), large.bytes()), (512, 2048));
/// assert_eq!((small.kind, small.language), (large.kind, large.language));
/// assert_eq!(small.steps[1], large.steps[1]);
///
/// // The client diagnostic in the report never appears in the source tree.
/// let diagnostic = &small.steps[3].query;
/// assert!(small.issue.contains(diagnostic));
/// assert!(small.files.iter().all(|file| !file.content.contains(diagnostic)));
/// ```
pub fn agent_task(seed: u64, case_id: u64, budget: usize) -> AgentTask {
    assert!((MIN_BYTES..=MAX_BYTES).contains(&budget));
    let (family, language) = super::schedule(seed, case_id, TASK_KINDS.len());
    let defect = &DEFECTS[family];
    let mut rng = Stream(seed ^ Stream(case_id).next());
    let graph = Graph::build(defect, LANGUAGES[language], budget, &mut Stream(rng.next()));
    let (issue, steps) = session::build(&graph, defect, budget, Stream(rng.next()));
    let (files, fixes) = tree::render(graph, defect, language, budget, Stream(rng.next()));
    let mut targets: Vec<_> = fixes.iter().map(|span| span.file).collect();
    targets.dedup();
    AgentTask {
        seed,
        id: case_id,
        kind: TASK_KINDS[family],
        language: LANGUAGES[language],
        files,
        issue,
        steps,
        targets,
        fixes,
    }
}
