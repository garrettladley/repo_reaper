use std::fmt::Write;

use repo_reaper_one_indexed::OneIndexed;

use super::{
    super::{SYNTAX, Syntax, source},
    Binding, DOMAINS, Defect, File, FixSpan, Graph, LANGUAGES, OBJECTS, Stream, shuffle,
};

impl Binding {
    fn declaration(&self, language: &str, value: Option<&str>) -> String {
        let name = &self.name;
        let op = self.operation;
        let quote = match language {
            "sql" | "postgresql" | "json" | "toml" | "xml" | "terraform" => '\'',
            _ => '"',
        };
        let sep = match language {
            "shell" | "fsharp" | "haskell" => " ",
            _ => ", ",
        };
        let mut args = format!("{quote}{}{quote}", self.profile);
        if let Some(value) = value {
            write!(args, "{sep}{quote}{value}{quote}").unwrap();
        }
        for input in &self.inputs {
            args.push_str(sep);
            match language {
                "sql" | "postgresql" => write!(args, "'{input}'").unwrap(),
                "php" => write!(args, "${input}").unwrap(),
                "shell" => write!(args, "\"${input}\"").unwrap(),
                "css" => write!(args, "var(--{input})").unwrap(),
                _ => args.push_str(input),
            }
        }
        let call = format!("{op}({args})");
        match language {
            "rust" => format!("pub const {name}: Rule = {call};"),
            "python" | "ruby" => format!("{name} = {call}"),
            "javascript" | "typescript" | "tsx" => format!("export const {name} = {call};"),
            "go" => format!("var {name} = {call}"),
            "java" => format!("static final Rule {name} = {call};"),
            "kotlin" | "scala" => format!("val {name} = {call}"),
            "c++" => format!("const auto {name} = {call};"),
            "swift" => format!("let {name} = {call}"),
            "lua" => format!("local {name} = {call}"),
            "elixir" => format!("def {name}(), do: {call}"),
            "markdown" => format!("- `{name}` → `{call}`"),
            "toml" => format!("{name} = \"{call}\""),
            "postgresql" | "sql" => format!("CREATE VIEW {name} AS SELECT {call} AS rule;"),
            "shell" => format!("{name}=$({op} {args})"),
            "php" => format!("${name} = {call};"),
            "csharp" => format!("static readonly Rule {name} = {call};"),
            "fsharp" => format!("let {name} = {op} {args}"),
            "dart" => format!("final {name} = {call};"),
            "zig" => format!("pub const {name} = {call};"),
            "haskell" => format!("{name} = {op} {args}"),
            "c" => format!("static Rule {name}(void) {{ return {call}; }}"),
            "vue" => format!("<script setup>const {name} = {call}</script>"),
            "css" => format!(":root {{ --{name}: {call}; }}"),
            "yaml" => format!("{name}: {call}"),
            "json" => format!(r#"{{"{name}":"{call}"}}"#),
            "terraform" => format!("locals {{ {name} = \"{call}\" }}"),
            "xml" => format!(r#"<rule name="{name}" expr="{call}"/>"#),
            _ => unreachable!("missing binding syntax for {language}"),
        }
    }
}

struct Module {
    syntax: &'static Syntax,
    declarations: Vec<(String, String)>,
}

impl Module {
    fn new(bindings: Vec<Binding>, language: usize) -> Self {
        let declarations = bindings
            .into_iter()
            .map(|node| {
                let render = |value| node.declaration(LANGUAGES[language], value);
                (
                    render(node.value.map(|v| v.0)),
                    render(node.value.map(|v| v.1)),
                )
            })
            .collect();
        Self {
            syntax: &SYNTAX[language],
            declarations,
        }
    }

    fn minimum(&self) -> usize {
        // One newline per declaration and at least one between separate hunks.
        self.declarations
            .iter()
            .map(|(line, _)| line.len() + 2)
            .sum::<usize>()
            - 1
    }

    fn render(
        &self,
        file: usize,
        width: usize,
        rng: &mut Stream,
        fixes: &mut Vec<FixSpan>,
    ) -> String {
        let mut out = String::with_capacity(width + 192);
        let mut spare = width - self.minimum();
        let newline = rng.pick(&["\n", "\n\n", "\r\n"]);
        for (i, (before, after)) in self.declarations.iter().enumerate() {
            if i != 0 {
                out.push('\n');
            }
            let at = out.len();
            let end = at + rng.index(spare + 1);
            source::background(&mut out, end, self.syntax, rng, newline);
            // Keep incomplete background lines at the end of excerpts only.
            out.truncate(out.rfind('\n').map_or(0, |n| n + 1));
            spare -= out.len() - at;
            if before != after {
                let line = OneIndexed::from_zero_indexed(out.matches('\n').count());
                fixes.push(FixSpan {
                    file,
                    start: line,
                    end: line,
                });
            }
            out.push_str(before);
            out.push('\n');
        }
        source::background(&mut out, width, self.syntax, rng, newline);
        out
    }
}

fn modules(
    graph: Graph,
    defect: &Defect,
    language: usize,
    count: usize,
    budget: usize,
    rng: &mut Stream,
) -> Vec<Module> {
    let merge = count >= 8 && rng.index(2) == 0;
    let extras = count + usize::from(merge) - graph.nodes.len() - 1;
    let paired = if budget >= 2048 {
        rng.index(extras / 3 + 1)
    } else {
        0
    };
    let distractors = graph.distractors(extras + paired, defect, LANGUAGES[language], budget, rng);
    let mut groups: Vec<_> = graph.nodes.into_iter().map(|node| vec![node]).collect();
    if merge {
        // The entry may share local defaults with its implementation.
        // A scan shows the first occurrence per file. Define a dependency
        // before the caller so the latter cannot obscure its outgoing edges.
        let later = 1 + rng.index(groups.len() - 1);
        let earlier = rng.index(later);
        let mut pair = groups.remove(later);
        pair.append(&mut groups[earlier]);
        groups[earlier] = pair;
    }
    let mut modules = vec![
        Module::new(groups.remove(0), language),
        Module::new(vec![graph.test], language),
    ];
    let mut distractors = distractors.into_iter();
    for i in 0..extras {
        groups.push(
            distractors
                .by_ref()
                .take(1 + usize::from(i < paired))
                .collect(),
        );
    }
    // Apply the same mix of main language and supporting formats to both
    // live and unrelated bindings. Directory and filename are assigned later.
    for group in groups {
        let syntax = if rng.index(4) == 0 {
            let extra = rng.pick(&["json", "yaml", "toml", "sql", "xml", "markdown"]);
            LANGUAGES.iter().position(|&lang| lang == extra).unwrap()
        } else {
            language
        };
        modules.push(Module::new(group, syntax));
    }
    shuffle(&mut modules, rng);
    modules
}

pub(super) fn render(
    graph: Graph,
    defect: &Defect,
    language: usize,
    budget: usize,
    mut rng: Stream,
) -> (Vec<File>, Vec<FixSpan>) {
    let count = if budget < 1024 {
        5
    } else {
        (budget / 1024).clamp(8, 512).max(graph.nodes.len() + 3)
    };
    let modules = modules(graph, defect, language, count, budget, &mut rng);
    // Reserve complete statements before allocating random lengths. Once
    // there is room, every file has the same floor irrespective of its role.
    let floor = modules.iter().map(Module::minimum).max().unwrap();
    let floor = if floor * count <= budget { floor } else { 0 };
    let mut spare = budget
        - modules
            .iter()
            .map(|m| m.minimum().max(floor))
            .sum::<usize>();
    let weights: Vec<_> = (0..count)
        .map(|_| 256 + (rng.index(256) as u64).pow(2))
        .collect();
    let mut remaining = weights.iter().sum::<u64>();

    let mut domains = DOMAINS;
    let mut leaves = [
        "codec", "client", "schema", "handler", "models", "reader", "service", "store",
    ];
    shuffle(&mut domains, &mut rng);
    shuffle(&mut leaves, &mut rng);
    let roots = [
        "src",
        "lib",
        rng.pick(&["pkg", "services", "app", "modules"]),
    ];
    let siblings = 4 + rng.index(5);
    let mut fixes = Vec::new();
    let mut files = Vec::with_capacity(count);
    for (i, (module, weight)) in modules.into_iter().zip(weights).enumerate() {
        let extra = (spare as u64 * weight / remaining) as usize;
        spare -= extra;
        remaining -= weight;
        let width = module.minimum().max(floor) + extra;
        let group = i / siblings;
        let mut dir = format!(
            "{}/{}",
            roots[group % roots.len()],
            domains[group % domains.len()]
        );
        if group >= domains.len() {
            write!(dir, "/{}", OBJECTS[group / domains.len() - 1]).unwrap();
        }
        let path = format!("{dir}/{}.{}", leaves[i % siblings], module.syntax.ext);
        let content = module.render(i, width, &mut rng, &mut fixes);
        files.push(File { path, content });
    }
    (files, fixes)
}

#[test]
fn widest_compact_bindings_fit_the_minimum_budget() {
    // Bound each field independently, even when the widest operation and
    // value come from different defects. The two private edges can both be
    // on the entry or split across a chain.
    let api = "export_analytics_attachment";
    let part = "attachment_settings";
    let widest = |name: &str, op, value, inputs: &[&str]| {
        let mut binding = Binding::new("analytics", name.to_owned(), op);
        binding.inputs = inputs.iter().map(|s| (*s).to_owned()).collect();
        LANGUAGES
            .iter()
            .map(|lang| binding.declaration(lang, value).len() + 1)
            .max()
            .unwrap()
    };
    let test = widest(&format!("test_{api}"), "boundedWait", None, &[api]);
    let leaf = widest(part, "normalize", Some("attempts=1"), &[]);
    let parent = widest(part, "normalize", Some("attempts=1"), &[part]);
    let fork = widest(api, "dispatch", None, &[part, part]) + leaf;
    let chain = widest(api, "dispatch", None, &[part]) + parent;
    // One more leaf belongs to a different profile.
    assert!(test + fork.max(chain) + leaf * 2 <= super::MIN_BYTES);
}
