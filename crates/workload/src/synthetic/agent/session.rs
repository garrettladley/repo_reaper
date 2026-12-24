use std::fmt::Write;

use super::{super::MAX_QUERY_BYTES, Defect, Graph, Step, Stream};

fn report(graph: &Graph, defect: &Defect, budget: usize, rng: &mut Stream) -> (String, String) {
    let entry = &graph.nodes[0];
    let api = &entry.name;
    let profile = entry.profile;
    let test = &graph.test.name;
    let suite = rng.pick(&["integration", "contract", "smoke", "roundtrip"]);
    let environment = rng.pick(&["nightly", "production", "CI", "staging"]);
    let code = 1000 + rng.index(9000);
    // Client-side diagnostics and legacy routes are intentionally absent
    // from the service tree. The exact negative probe is always in the issue.
    let diagnostic = match rng.index(5) {
        0 => format!("SDK-{code}"),
        1 => format!("{api}Exception"),
        2 => format!("/v1/{api}"),
        3 => format!("ERR_{code}_{profile}"),
        _ => format!("{api}_legacy"),
    };
    let (summary, detail) = if rng.index(2) == 0 {
        (defect.symptom, defect.example)
    } else {
        (defect.example, defect.symptom)
    };
    let title = format!("[{profile}] {api} regression on {environment}");
    let issue = match rng.index(9) {
        0 => format!("[{profile}] {api} ({diagnostic}) — {summary}"),
        1 => format!(
            "{title}\n{summary}.\n\nReproduction\nRun {suite}::{test} twice with a fresh fixture.\nClient output: {diagnostic}"
        ),
        2 => format!(
            "## Summary\n\n{summary}. {detail}.\n\n### Steps to reproduce\n1. Start the {profile} service.\n\
             2. Invoke `{api}`.\n3. Compare the returned data to the previous release.\n\n\
             ### Test output\n```\n{suite}::{test} FAILED\n{diagnostic}\n```"
        ),
        3 => format!(
            "{title}\n{summary}\n\nTraceback (most recent call last)\n    in {test}\n    \
             at {api} (client)\nAssertionError: {diagnostic}"
        ),
        4 => format!(
            "FAILED {suite}::{test} [{profile}]\n> assert {api}(payload) == expected\n\
             E   {diagnostic}\nE   {summary}\nrerun with the default client"
        ),
        5 => format!(
            "Subject: {title}\n\nWhen I call {api} with the default client, {diagnostic} shows up in the logs. \
             {summary}. {detail}. Running it outside the {suite} suite reproduces the problem. \
             It works with the earlier build and the same input. Where is the behavior controlled?"
        ),
        6 => format!(
            "<failure suite=\"{suite}\" profile=\"{profile}\" name=\"{test}\">\n  {api} — {diagnostic}\n  {summary}.\n</failure>"
        ),
        7 => format!(
            "{summary}.\n\nCan we restore the old behavior of {api} for the {profile} profile?\n\n\
             | build | client log |\n| --- | --- |\n| previous | ok |\n| {environment} | {diagnostic} |"
        ),
        _ => {
            let mut text = format!("{title}\n{summary}\n\nAttached worker logs\n```log\n");
            for i in 0..(budget / 128).clamp(8, 384) {
                writeln!(
                    &mut text,
                    "worker={} request={:016x} {suite}::{test} {diagnostic} profile={profile}",
                    i % 16,
                    rng.next()
                )
                .unwrap();
                if text.len() + 192 > MAX_QUERY_BYTES {
                    break;
                }
            }
            text.push_str("```");
            text
        }
    };
    (issue, diagnostic)
}

pub(super) fn build(
    graph: &Graph,
    defect: &Defect,
    budget: usize,
    mut rng: Stream,
) -> (String, Vec<Step>) {
    let (issue, diagnostic) = report(graph, defect, budget, &mut rng);
    let entry = &graph.nodes[0];
    let api = &entry.name;
    let profile = entry.profile;
    let pattern = match rng.index(4) {
        0 if issue.contains(&graph.test.name) => format!(r"\b{}\b", graph.test.name),
        1 => format!(r"\b{api}\b"),
        _ => format!(r"\b{api}\b.*\b{profile}\b"),
    };
    let public = |mode, query| Step {
        mode,
        query,
        requires: Vec::new(),
    };
    let mut steps = vec![
        public("ranked", issue.clone()),
        public("literal", api.clone()),
        public("regex", pattern),
        public("literal", diagnostic),
    ];
    let private = &graph.nodes[1..];
    // The first three discoveries expose all remaining names, including
    // both branches in a five-node graph. Never inject a file path.
    for node in private.iter().take(3) {
        let name = &node.name;
        let (mode, query) = match rng.index(3) {
            0 => ("literal", name.clone()),
            1 => ("regex", format!(r"\b{name}\b")),
            _ => ("regex", format!(r"\b{name}\b.*\b{profile}\b")),
        };
        steps.push(Step {
            mode,
            query,
            requires: vec![name.clone()],
        });
    }
    if private.len() == 2 {
        let name = &rng.pick(&[&private[0], &private[1]]).name;
        steps.push(Step {
            mode: "ranked",
            query: format!("{api} {name} {profile}"),
            requires: vec![name.clone()],
        });
    }
    let last = &private[private.len() - 1].name;
    let other = &private[private.len() - 2].name;
    let (mode, query) = match rng.index(3) {
        0 => ("regex", format!(r"\b(?:{other}|{last})\b.*\b{profile}\b")),
        1 => ("ranked", format!("{profile} {other} {last}")),
        _ => (
            "ranked",
            format!("{other} {last}\n{}", issue.lines().next().unwrap()),
        ),
    };
    steps.push(Step {
        mode,
        query,
        requires: vec![other.clone(), last.clone()],
    });
    (issue, steps)
}
