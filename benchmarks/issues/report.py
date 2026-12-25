"""Summarize paired retrieval results. Resample whole repositories, never individual queries.

Labels are the existing files changed by a fix. Useful unchanged files are unjudged,
so scores measure localization, not whether an agent can fix the issue.
"""

import random
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Annotated

import typer

from benchmarks.common.cli import command, emit
from benchmarks.common.data import Record
from benchmarks.common.metrics import Scores, means, metrics
from benchmarks.issues.models import Labels, Row, Windows
from benchmarks.issues.passages import limits, score_spans
from benchmarks.issues.runs import Rows, load, transport, validate, validate_pair

# Scores by task or repository.
Table = Mapping[str, Scores]
# Means of integer counts stay integers in the report, as Python computes them.
Number = int | float
Change = dict[str, Number | list[Number]]
QuerySummary = dict[str, Number | list[Number] | Change]
PassageQuery = dict[str, Number | dict[str, Number] | Change]


class PassageSummary(Record):
    """The JSON report lists each query at the top level in place of queries."""

    lines: int | None
    context_lines: int | None
    edits: int
    queries: dict[str, PassageQuery]


class Summary(Record):
    """The JSON report lists each query at the top level in place of queries."""

    tasks: int
    repositories: int
    excluded_targets: int
    targets: int
    mean_rg_candidates: Number
    rg_uncapped_recall: float
    seconds: float
    k: int
    checked_file_counts: int | None = None
    passages: PassageSummary | None = None
    probes: str | None = None
    tasks_with_probes: int | None = None
    suggest_seconds: float | None = None
    given_probes: dict[str, dict[str, Number]] | None = None
    queries: dict[str, QuerySummary]
    changed_sessions: int | None = None
    transport: str | None = None
    json_bytes: int | None = None
    input_bytes: int | None = None
    count_rg_seconds: float | None = None
    reranking: Change | None = None
    rg_seconds: float | None = None
    rerank_seconds: float | None = None
    candidate_funnel: list[Number] | None = None


def interval(deltas: Mapping[str, list[float]]) -> list[float]:
    rng = random.Random(0x5EEDCAFE)
    groups = [(sum(deltas[key]), len(deltas[key])) for key in sorted(deltas)]
    estimates = []
    for _ in range(2000):
        draw = rng.choices(groups, k=len(groups))
        estimates.append(sum(s for s, _ in draw) / sum(n for _, n in draw))
    estimates.sort()
    return [estimates[50], estimates[1949]]


def repo_scores(repos: Mapping[str, str], table: Table) -> dict[str, Scores]:
    groups = defaultdict(list)
    for ident, scores in table.items():
        groups[repos[ident]].append(scores)
    return {repo: means(group) for repo, group in groups.items()}


def paired(repos: Mapping[str, str], current: Table, previous: Table, key: str) -> Change:
    deltas = defaultdict(list)
    for ident, repo in repos.items():
        deltas[repo].append(current[ident][key] - previous[ident][key])
    flat = [delta for group in deltas.values() for delta in group]
    return {
        key + '_delta': statistics.mean(flat),
        key + '_delta_ci95': interval(deltas),
        'wins': sum(delta > 0 for delta in flat),
        'losses': sum(delta < 0 for delta in flat),
    }


def paired_files(repos: Mapping[str, str], current: Table, previous: Table) -> Change:
    """Wins and losses count recall only."""
    change = paired(repos, current, previous, 'recall')
    for metric in ('f1', 'mrr', 'map', 'ndcg'):
        result = paired(repos, current, previous, metric)
        change.update((key, value) for key, value in result.items() if key.startswith(metric + '_'))
    return change


def passage_budget(rows: Rows) -> int:
    settings = {(row.lines, row.context_lines) for row in rows.values()}
    if len(settings) != 1:
        raise ValueError('different passage budgets')
    lines, context_lines = settings.pop()
    return sum(limits(10, lines, context_lines))


def selections(row: Row) -> tuple[Windows, Labels]:
    if row.windows is None or row.edits is None:
        raise ValueError(f'missing passages for {row.id}')
    return row.windows, row.edits


def check_passages(rows: Rows, baseline: Rows, compare_allocation: bool) -> None:
    if passage_budget(baseline) != passage_budget(rows):
        raise ValueError('different maximum line budgets')
    for ident, row in rows.items():
        previous = baseline[ident]
        if previous.edits != row.edits:
            raise ValueError(f'different edit labels for {ident}')
        if compare_allocation and (previous.lines == row.lines or previous.ranked != row.ranked):
            raise ValueError(f'expected different allocations of the same ranking for {ident}')
        if not compare_allocation and previous.lines != row.lines:
            raise ValueError(f'different passage allocation for {ident}')


def passages(
    rows: Rows, repos: Mapping[str, str], k: int, baseline: Rows | None, compare_allocation: bool
) -> PassageSummary:
    passage_budget(rows)
    if baseline is not None:
        check_passages(rows, baseline, compare_allocation)

    def scores(table: Rows, query: str, source: str) -> dict[str, Scores]:
        result = {}
        for ident, row in table.items():
            windows, edits = selections(row)
            result[ident] = score_spans(row.ranked[query], windows[query][source], edits, k)
        return result

    sample = next(iter(rows.values()))
    queries: dict[str, PassageQuery] = {}
    for query, sources in selections(sample)[0].items():
        variants = {source: scores(rows, query, source) for source in sources}
        result: PassageQuery = {source: means(table.values()) for source, table in variants.items()}
        for source in variants.keys() - {'rr'}:
            result['rr_vs_' + source] = paired(repos, variants['rr'], variants[source], 'edit_recall')
        if baseline is not None:
            prior = scores(baseline, query, 'rr')
            result['rr_vs_baseline'] = paired(repos, variants['rr'], prior, 'edit_recall')
            if compare_allocation:
                result['baseline'] = means(prior.values())
                result['short_rankings'] = sum(len(row.ranked[query]) < k for row in rows.values())
        queries[query] = result
    return PassageSummary(
        lines=sample.lines,
        context_lines=sample.context_lines,
        edits=sum(len(blocks) for row in rows.values() for blocks in selections(row)[1].values()),
        queries=queries,
    )


def total(values: Iterable[float | None]) -> float:
    """Sum timings that every agent session records."""
    result = 0.0
    for value in values:
        if value is None:
            raise ValueError('missing agent timing')
        result += value
    return result


def agent_summary(
    summary: Summary, rows: Rows, repos: Mapping[str, str], tables: Mapping[str, Table], baseline: Rows | None
) -> None:
    if baseline is not None:
        summary.changed_sessions = sum(row.query_hash != baseline[ident].query_hash for ident, row in rows.items())
    formats = {transport(row) for row in rows.values()}
    if len(formats) != 1:
        raise ValueError('mixed agent input formats')
    summary.transport = formats.pop()
    if all(row.input_bytes is not None for row in rows.values()):
        summary.json_bytes = sum(row.json_bytes or 0 for row in rows.values())
        summary.input_bytes = sum(row.input_bytes or 0 for row in rows.values())
        summary.count_rg_seconds = total(row.count_rg_seconds for row in rows.values())
    summary.reranking = paired_files(repos, tables['agent'], tables['count'])
    summary.rg_seconds = total(row.rg_seconds for row in rows.values())
    summary.rerank_seconds = total(row.rerank_seconds for row in rows.values())

    def candidates(row: Row, step: int) -> int:
        steps = row.candidate_counts
        return steps[min(step, len(steps) - 1)] if bool(steps) else 0

    summary.candidate_funnel = [statistics.mean(candidates(row, step) for row in rows.values()) for step in range(3)]


def probe_summary(summary: Summary, rows: Rows, tables: Mapping[str, Table]) -> None:
    first = next(iter(rows.values()))
    summary.probes = 'fixed' if first.probes is None else first.probes
    active = [ident for ident, row in rows.items() if bool(row.candidate_counts) or bool(row.probe_count)]
    summary.tasks_with_probes = len(active)
    summary.suggest_seconds = sum(0.0 if row.suggest_seconds is None else row.suggest_seconds for row in rows.values())
    if 0 < len(active) < len(rows):
        summary.given_probes = {query: means([table[ident] for ident in active]) for query, table in tables.items()}


def summarize(
    rows: Rows,
    baseline: Rows | None = None,
    k: int = 10,
    *,
    compare_probes: bool = False,
    compare_allocation: bool = False,
) -> Summary:
    if not 1 <= k <= 10:
        raise ValueError('expected k in 1..10')
    if compare_probes and baseline is None:
        raise ValueError('comparing probe selection requires an agent baseline')
    if compare_allocation and (
        k != 10
        or compare_probes
        or not rows
        or baseline is None
        or not baseline
        or next(iter(rows.values())).windows is None
        or next(iter(baseline.values())).windows is None
    ):
        raise ValueError('comparing allocation requires paired passages for the same queries at k=10')
    if baseline is not None:
        validate_pair(rows, baseline, compare_probes)
    validate(rows)
    first = next(iter(rows.values()))
    repos = {ident: row.repo for ident, row in rows.items()}

    def scores(table: Rows, query: str) -> dict[str, Scores]:
        return {ident: metrics(row.ranked[query], row.relevant, k) for ident, row in table.items()}

    tables = {query: scores(rows, query) for query in first.ranked}
    queries: dict[str, QuerySummary] = {}
    for query, table in tables.items():
        by_repo = repo_scores(repos, table)
        repo_mean: Change = {**means(by_repo.values())}
        aggregate: QuerySummary = {**means(table.values()), 'repo_mean': repo_mean}
        if baseline is not None:
            previous = scores(baseline, query)
            aggregate.update(paired_files(repos, table, previous))
            repo_mean.update(paired_files({repo: repo for repo in by_repo}, by_repo, repo_scores(repos, previous)))
        queries[query] = aggregate
    summary = Summary(
        tasks=len(rows),
        repositories=len(set(repos.values())),
        excluded_targets=sum(len(row.missing) for row in rows.values()),
        targets=sum(len(row.relevant) for row in rows.values()),
        mean_rg_candidates=statistics.mean(row.candidates for row in rows.values()),
        rg_uncapped_recall=statistics.mean(row.candidate_hits / len(row.relevant) for row in rows.values()),
        seconds=sum(row.seconds for row in rows.values()),
        k=k,
        queries=queries,
    )
    if first.mode == 'run':
        summary.checked_file_counts = sum(bool(row.checked_count) for row in rows.values())
    if first.windows is not None:
        compared = baseline if baseline is not None and next(iter(baseline.values())).windows is not None else None
        summary.passages = passages(rows, repos, k, compared, compare_allocation)
    if 'agent' in tables or 'first_probe' in tables:
        probe_summary(summary, rows, tables)
    if 'agent' in tables:
        agent_summary(summary, rows, repos, tables, baseline if compare_probes else None)
    return summary


def flatten(summary: Summary | PassageSummary) -> dict[str, object]:
    """Splice the queries into the top level of the JSON report."""
    result: dict[str, object] = {key: value for key, value in summary.dump().items() if key != 'queries'}
    result.update(summary.queries)
    return result


def main(
    run: Annotated[Path, typer.Argument(help='scored run JSONL')],
    baseline: Annotated[Path | None, typer.Option(help='run JSONL with the same tasks and inputs')] = None,
    compare_probes: Annotated[
        bool, typer.Option('--compare-probes', help='compare agent sessions for the same issue with different probes')
    ] = False,
    compare_allocation: Annotated[
        bool,
        typer.Option('--compare-allocation', help='compare fixed and shared budgets at the same maximum and ranking'),
    ] = False,
    dataset: Annotated[str | None, typer.Option(help='select a source within a suite')] = None,
    language: Annotated[str | None, typer.Option(help='select a task language for fixes or Q&A')] = None,
    k: Annotated[int, typer.Option('-k', min=1, max=10, help='file ranking cutoff')] = 10,
) -> None:
    def read(path: Path) -> dict[str, Row]:
        return {
            key: row
            for key, row in load(path).items()
            if (dataset is None or row.dataset == dataset) and (language is None or row.language == language)
        }

    summary = summarize(
        read(run),
        read(baseline) if baseline else None,
        k,
        compare_probes=compare_probes,
        compare_allocation=compare_allocation,
    )
    report = flatten(summary)
    if summary.passages is not None:
        report['passages'] = flatten(summary.passages)
    emit(report, indent=2)


app = command(main, __doc__)

if __name__ == '__main__':
    app()
