"""Summarize paired retrieval results. Resample whole repositories, never individual queries.

Labels are the existing files changed by a fix. Useful unchanged files are unjudged,
so scores measure localization, not whether an agent can fix the issue.
"""
import argparse
from collections import defaultdict
from collections.abc import Mapping
import json
from pathlib import Path
import random
import statistics
from typing import Optional, TypedDict, Union

from benchmarks.common.metrics import Scores, means, metrics
from benchmarks.issues.models import Row
from benchmarks.issues.passages import limits, score_spans
from benchmarks.issues.runs import Rows, load, validate, validate_pair

# Scores by task or repository.
Table = Mapping[str, Scores]
Change = dict[str, Union[float, list[float]]]
QuerySummary = dict[str, Union[float, list[float], Change]]


class Summary(TypedDict, total=False):
    """The JSON report lists each query at the top level in place of queries."""
    tasks: int
    repositories: int
    excluded_targets: int
    targets: int
    mean_rg_candidates: float
    rg_uncapped_recall: float
    seconds: float
    k: int
    checked_file_counts: int
    passages: 'PassageSummary'
    probes: str
    tasks_with_probes: int
    suggest_seconds: float
    given_probes: dict[str, Scores]
    queries: dict[str, QuerySummary]
    changed_sessions: int
    transport: str
    json_bytes: int
    input_bytes: int
    count_rg_seconds: float
    reranking: Change
    rg_seconds: float
    rerank_seconds: float
    candidate_funnel: list[float]


class PassageSummary(TypedDict):
    lines: Optional[int]
    context_lines: Optional[int]
    edits: int
    queries: dict[str, dict[str, Union[int, Scores, Change]]]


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
    return {key + '_delta': statistics.mean(flat), key + '_delta_ci95': interval(deltas),
            'wins': sum(delta > 0 for delta in flat), 'losses': sum(delta < 0 for delta in flat)}


def paired_files(repos: Mapping[str, str], current: Table, previous: Table) -> Change:
    """Wins and losses count recall only."""
    change = paired(repos, current, previous, 'recall')
    for metric in ('f1', 'mrr', 'map', 'ndcg'):
        result = paired(repos, current, previous, metric)
        change.update((key, value) for key, value in result.items() if key.startswith(metric + '_'))
    return change


def passage_budget(rows: Rows) -> int:
    settings = {(row.get('lines'), row.get('context_lines')) for row in rows.values()}
    if len(settings) != 1:
        raise ValueError('different passage budgets')
    lines, context_lines = settings.pop()
    return sum(limits(10, lines, context_lines))


def check_passages(rows: Rows, baseline: Rows, compare_allocation: bool) -> None:
    if passage_budget(baseline) != passage_budget(rows):
        raise ValueError('different maximum line budgets')
    for ident, row in rows.items():
        previous = baseline[ident]
        if previous['edits'] != row['edits']:
            raise ValueError(f'different edit labels for {ident}')
        if compare_allocation:
            if previous['lines'] == row['lines'] or previous['ranked'] != row['ranked']:
                raise ValueError(f'expected different allocations of the same ranking for {ident}')
        elif previous['lines'] != row['lines']:
            raise ValueError(f'different passage allocation for {ident}')


def passages(rows: Rows, repos: Mapping[str, str], k: int, baseline: Optional[Rows],
             compare_allocation: bool) -> PassageSummary:
    passage_budget(rows)
    if baseline is not None:
        check_passages(rows, baseline, compare_allocation)

    def scores(table: Rows, query: str, source: str) -> dict[str, Scores]:
        return {ident: score_spans(row['ranked'][query], row['windows'][query][source], row['edits'], k)
                for ident, row in table.items()}

    sample = next(iter(rows.values()))
    queries = {}
    for query, sources in sample['windows'].items():
        variants = {source: scores(rows, query, source) for source in sources}
        result: dict[str, Union[int, Scores, Change]] = {
            source: means(table.values()) for source, table in variants.items()}
        for source in variants.keys() - {'rr'}:
            result['rr_vs_' + source] = paired(repos, variants['rr'], variants[source], 'edit_recall')
        if baseline is not None:
            prior = scores(baseline, query, 'rr')
            result['rr_vs_baseline'] = paired(repos, variants['rr'], prior, 'edit_recall')
            if compare_allocation:
                result['baseline'] = means(prior.values())
                result['short_rankings'] = sum(len(row['ranked'][query]) < k for row in rows.values())
        queries[query] = result
    return PassageSummary(lines=sample['lines'], context_lines=sample.get('context_lines'),
                          edits=sum(len(blocks) for row in rows.values() for blocks in row['edits'].values()),
                          queries=queries)


def agent_summary(rows: Rows, repos: Mapping[str, str], tables: Mapping[str, Table],
                  baseline: Optional[Rows]) -> Summary:
    summary = Summary()
    if baseline is not None:
        summary['changed_sessions'] = sum(row['query_hash'] != baseline[ident]['query_hash']
                                          for ident, row in rows.items())
    formats = {row.get('transport', 'lines') for row in rows.values()}
    if len(formats) != 1:
        raise ValueError('mixed agent input formats')
    summary['transport'] = formats.pop()
    if all('input_bytes' in row for row in rows.values()):
        summary['json_bytes'] = sum(row['json_bytes'] for row in rows.values())
        summary['input_bytes'] = sum(row['input_bytes'] for row in rows.values())
        summary['count_rg_seconds'] = sum(row['count_rg_seconds'] for row in rows.values())
    summary['reranking'] = paired_files(repos, tables['agent'], tables['count'])
    summary['rg_seconds'] = sum(row['rg_seconds'] for row in rows.values())
    summary['rerank_seconds'] = sum(row['rerank_seconds'] for row in rows.values())

    def candidates(row: Row, step: int) -> int:
        steps = row['candidate_counts']
        return steps[min(step, len(steps) - 1)] if steps else 0

    summary['candidate_funnel'] = [statistics.mean(candidates(row, step) for row in rows.values())
                                   for step in range(3)]
    return summary


def summarize(rows: Rows, baseline: Optional[Rows] = None, k: int = 10, *, compare_probes: bool = False,
              compare_allocation: bool = False) -> Summary:
    if not 1 <= k <= 10:
        raise ValueError('expected k in 1..10')
    if compare_probes and baseline is None:
        raise ValueError('comparing probe selection requires an agent baseline')
    if compare_allocation and (k != 10 or compare_probes or not rows or not baseline
                               or 'windows' not in next(iter(rows.values()))
                               or 'windows' not in next(iter(baseline.values()))):
        raise ValueError('comparing allocation requires paired passages for the same queries at k=10')
    if baseline is not None:
        validate_pair(rows, baseline, compare_probes)
    validate(rows)
    first = next(iter(rows.values()))
    repos = {ident: row['repo'] for ident, row in rows.items()}
    summary = Summary(
        tasks=len(rows), repositories=len(set(repos.values())),
        excluded_targets=sum(len(row['missing']) for row in rows.values()),
        targets=sum(len(row['relevant']) for row in rows.values()),
        mean_rg_candidates=statistics.mean(row['candidates'] for row in rows.values()),
        rg_uncapped_recall=statistics.mean(row['candidate_hits'] / len(row['relevant']) for row in rows.values()),
        seconds=sum(row['seconds'] for row in rows.values()), k=k)
    if first.get('mode') == 'run':
        summary['checked_file_counts'] = sum(bool(row.get('checked_count')) for row in rows.values())
    if 'windows' in first:
        compared = baseline if baseline and 'windows' in next(iter(baseline.values())) else None
        summary['passages'] = passages(rows, repos, k, compared, compare_allocation)

    def scores(table: Rows, query: str) -> dict[str, Scores]:
        return {ident: metrics(row['ranked'][query], row['relevant'], k) for ident, row in table.items()}

    tables = {query: scores(rows, query) for query in first['ranked']}
    if 'agent' in tables or 'first_probe' in tables:
        summary['probes'] = first.get('probes', 'fixed')
        active = [ident for ident, row in rows.items() if row.get('candidate_counts') or row.get('probe_count')]
        summary['tasks_with_probes'] = len(active)
        summary['suggest_seconds'] = sum(row.get('suggest_seconds', 0.0) for row in rows.values())
        if 0 < len(active) < len(rows):
            summary['given_probes'] = {query: means([table[ident] for ident in active])
                                       for query, table in tables.items()}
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
    summary['queries'] = queries
    if 'agent' in tables:
        summary.update(agent_summary(rows, repos, tables, baseline if compare_probes else None))
    return summary


def flatten(summary: Mapping[str, object]) -> dict[str, object]:
    """Splice the queries into the top level of the JSON report."""
    result: dict[str, object] = {}
    for key, value in summary.items():
        if key == 'queries' and isinstance(value, dict):
            result.update(value)
        else:
            result[key] = value
    return result


class Args(argparse.Namespace):
    run: Path
    baseline: Optional[Path]
    compare_probes: bool
    compare_allocation: bool
    dataset: Optional[str]
    language: Optional[str]
    k: int


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--compare-probes', action='store_true',
                        help='compare agent sessions for the same issue with different probes')
    parser.add_argument('--compare-allocation', action='store_true',
                        help='compare fixed and shared budgets at the same maximum and ranking')
    parser.add_argument('--dataset', help='select a source within a suite')
    parser.add_argument('--language', help='select a task language for fixes or Q&A')
    parser.add_argument('-k', type=int, choices=range(1, 11), default=10)
    args = parser.parse_args(namespace=Args())

    def read(path: Path) -> dict[str, Row]:
        return {key: row for key, row in load(path).items()
                if (args.dataset is None or row['dataset'] == args.dataset)
                and (args.language is None or row.get('language') == args.language)}

    summary = summarize(read(args.run), read(args.baseline) if args.baseline else None, args.k,
                        compare_probes=args.compare_probes, compare_allocation=args.compare_allocation)
    report = flatten(summary)
    if 'passages' in summary:
        report['passages'] = flatten(summary['passages'])
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
