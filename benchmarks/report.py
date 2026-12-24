#!/usr/bin/env python3
"""Summarize paired retrieval results. Resample whole repositories, never individual queries."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics

from issues import metrics
from passages import limits, score_spans


def load(path):
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row['id'] in rows:
            raise ValueError(f"duplicate task {row['id']}")
        rows[row['id']] = row
    if not rows:
        raise ValueError('empty run')
    return rows


def interval(deltas):
    rng = random.Random(0x5EEDCAFE)
    groups = [(sum(deltas[key]), len(deltas[key])) for key in sorted(deltas)]
    estimates = []
    for _ in range(2000):
        draw = rng.choices(groups, k=len(groups))
        estimates.append(sum(s for s, _ in draw) / sum(n for _, n in draw))
    estimates.sort()
    return [estimates[50], estimates[1949]]


def means(values):
    return {key: statistics.mean(v[key] for v in values) for key in values[0]}


def repo_scores(rows, values):
    groups = defaultdict(list)
    for ident, scores in values.items():
        groups[rows[ident]['repo']].append(scores)
    return {repo: means(group) for repo, group in groups.items()}


def paired(rows, current, previous, key):
    deltas = defaultdict(list)
    wins = losses = 0
    for ident, row in rows.items():
        delta = current[ident][key] - previous[ident][key]
        deltas[row['repo']].append(delta)
        wins += int(delta > 0)
        losses += int(delta < 0)
    return {key + '_delta': statistics.mean(d for v in deltas.values() for d in v),
            key + '_delta_ci95': interval(deltas), 'wins': wins, 'losses': losses}


def paired_files(rows, current, previous):
    change = paired(rows, current, previous, 'recall')
    for metric in ('f1', 'mrr', 'map', 'ndcg'):
        result = paired(rows, current, previous, metric)
        change.update((key, value) for key, value in result.items() if key.startswith(metric + '_'))
    return change


def passage_budget(rows):
    settings = {(row.get('lines'), row.get('context_lines')) for row in rows.values()}
    if len(settings) != 1:
        raise ValueError('different passage budgets')
    lines, context_lines = settings.pop()
    return sum(limits(10, lines, context_lines))


def passages(rows, k, baseline=None, compare_allocation=False):
    sample = next(iter(rows.values()))
    budget = passage_budget(rows)
    if baseline is not None:
        if passage_budget(baseline) != budget:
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
    summary = {'lines': sample['lines'], 'context_lines': sample.get('context_lines'),
               'edits': sum(len(edits) for row in rows.values() for edits in row['edits'].values())}
    for query, sources in sample['windows'].items():
        def scores(row, source):
            return score_spans(row['ranked'][query], row['windows'][query][source], row['edits'], k)
        variants = {source: {ident: scores(row, source) for ident, row in rows.items()}
                    for source in sources}
        result = {key: means(list(values.values())) for key, values in variants.items()}
        for source in variants.keys() - {'rr'}:
            result['rr_vs_' + source] = paired(rows, variants['rr'], variants[source], 'edit_recall')
        if baseline is not None:
            prior = {ident: scores(row, 'rr') for ident, row in baseline.items()}
            result['rr_vs_baseline'] = paired(rows, variants['rr'], prior, 'edit_recall')
            if compare_allocation:
                result['baseline'] = means(list(prior.values()))
                result['short_rankings'] = sum(len(row['ranked'][query]) < k for row in rows.values())
        summary[query] = result
    return summary


def validate(rows):
    if not rows:
        raise ValueError('no tasks in the requested subset')
    first = next(iter(rows.values()))
    for ident, row in rows.items():
        if (any(row.get(key) != first.get(key)
                for key in ('binary', 'algo', 'split', 'mode', 'corpus_policy', 'probes'))
                or (row.get('dataset') == 'atlas') != (first.get('dataset') == 'atlas')
                or ('windows' in first) != ('windows' in row)):
            raise ValueError(f'mixed run settings for {ident}')
        if row['ranked'].keys() != first['ranked'].keys():
            raise ValueError(f'mixed query types for {ident}')
        if not row['relevant'] or any(len(paths) > 10 or len(set(paths)) != len(paths)
                                      for paths in row['ranked'].values()):
            raise ValueError(f'invalid labels or ranking for {ident}')
        if 'agent' in row['ranked']:
            steps = row['candidate_counts']
            count = row['candidates']
            if (len(steps) > 3 or steps != sorted(steps) or any(n < 0 for n in steps)
                    or (steps[-1] if steps else 0) != count
                    or any(len(paths) > count for paths in row['ranked'].values())
                    or not 0 <= row['candidate_hits'] <= min(count, len(row['relevant']))):
                raise ValueError(f'inconsistent probe counts for {ident}')
        if 'first_probe' in row['ranked']:
            if (row.get('probe_count') not in range(4)
                    or (not row['probe_count'] and (row['candidates'] or any(row['ranked'].values())))):
                raise ValueError(f'inconsistent direct probe session for {ident}')


def summarize(rows, baseline=None, k=10, *, compare_probes=False, compare_allocation=False):
    if not 1 <= k <= 10:
        raise ValueError('expected k in 1..10')
    if compare_probes and baseline is None:
        raise ValueError('comparing probe selection requires an agent baseline')
    if compare_allocation and (k != 10 or compare_probes or not rows or not baseline
                               or 'windows' not in next(iter(rows.values()))
                               or 'windows' not in next(iter(baseline.values()))):
        raise ValueError('comparing allocation requires paired passages for the same queries at k=10')
    if baseline is not None:
        if rows.keys() != baseline.keys():
            raise ValueError('different task sets')
        validate(baseline)
        for ident, row in rows.items():
            old = baseline[ident]
            if row.get('corpus_policy') != old.get('corpus_policy'):
                raise ValueError(f'different corpus policy for {ident}')
            if any(row[key] != old[key] for key in
                   ('repo', 'dataset', 'base', 'relevant', 'files', 'bytes', 'missing')):
                raise ValueError(f'different input for {ident}')
            if compare_probes:
                if (row.get('mode') != 'agent' or old.get('mode') != 'agent'
                        or not row.get('issue_hash') or row['issue_hash'] != old.get('issue_hash')
                        or row.get('transport', 'lines') != old.get('transport', 'lines')
                        or row.get('context') != old.get('context')):
                    raise ValueError(f'different issue or search protocol for {ident}')
            elif row['query_hash'] != old['query_hash']:
                raise ValueError(f'different query for {ident}')
            if row['ranked'].keys() != old['ranked'].keys():
                raise ValueError(f'different query types for {ident}')
    validate(rows)
    summary = {
        'tasks': len(rows), 'repositories': len({row['repo'] for row in rows.values()}),
        'excluded_targets': sum(len(row['missing']) for row in rows.values()),
        'targets': sum(len(row['relevant']) for row in rows.values()),
        'mean_rg_candidates': statistics.mean(row['candidates'] for row in rows.values()),
        'rg_uncapped_recall': statistics.mean(row['candidate_hits'] / len(row['relevant']) for row in rows.values()),
        'seconds': sum(row['seconds'] for row in rows.values()),
        'k': k,
    }
    if next(iter(rows.values())).get('mode') == 'run':
        summary['checked_file_counts'] = sum(bool(row.get('checked_count')) for row in rows.values())
    if 'windows' in next(iter(rows.values())):
        compare_spans = baseline is not None and 'windows' in next(iter(baseline.values()))
        summary['passages'] = passages(rows, k, baseline if compare_spans else None, compare_allocation)
    queries = next(iter(rows.values()))['ranked']
    if 'agent' in queries or 'first_probe' in queries:
        summary['probes'] = next(iter(rows.values())).get('probes', 'fixed')
        active = {ident for ident, row in rows.items()
                  if row.get('candidate_counts') or row.get('probe_count')}
        summary['tasks_with_probes'] = len(active)
        summary['suggest_seconds'] = sum(v.get('suggest_seconds', 0.0) for v in rows.values())
        if 0 < len(active) < len(rows):
            summary['given_probes'] = {}
    for query in queries:
        def values(row):
            return metrics(row['ranked'][query], row['relevant'], k)
        current = {ident: values(row) for ident, row in rows.items()}
        if 'given_probes' in summary:
            summary['given_probes'][query] = means([score for ident, score in current.items() if ident in active])
        aggregate = means(list(current.values()))
        by_repo = repo_scores(rows, current)
        aggregate['repo_mean'] = means(list(by_repo.values()))
        if baseline is not None:
            previous = {ident: values(row) for ident, row in baseline.items()}
            aggregate.update(paired_files(rows, current, previous))
            units = {repo: {'repo': repo} for repo in by_repo}
            aggregate['repo_mean'].update(paired_files(units, by_repo, repo_scores(rows, previous)))
        summary[query] = aggregate
    if 'agent' in summary:
        if compare_probes:
            summary['changed_sessions'] = sum(row['query_hash'] != baseline[ident]['query_hash']
                                              for ident, row in rows.items())
        formats = {row.get('transport', 'lines') for row in rows.values()}
        if len(formats) != 1:
            raise ValueError('mixed agent input formats')
        summary['transport'] = formats.pop()
        if all('input_bytes' in v for v in rows.values()):
            for key in ('json_bytes', 'input_bytes', 'count_rg_seconds'):
                summary[key] = sum(v[key] for v in rows.values())
        def compare(query):
            return {ident: metrics(row['ranked'][query], row['relevant'], k)
                    for ident, row in rows.items()}
        summary['reranking'] = paired_files(rows, compare('agent'), compare('count'))
        summary['rg_seconds'] = sum(v['rg_seconds'] for v in rows.values())
        summary['rerank_seconds'] = sum(v['rerank_seconds'] for v in rows.values())
        def candidates(row, i):
            steps = row['candidate_counts']
            return steps[min(i, len(steps) - 1)] if steps else 0
        summary['candidate_funnel'] = [statistics.mean(candidates(v, i) for v in rows.values())
                                       for i in range(3)]
    return summary


def main():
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
    args = parser.parse_args()

    def read(path):
        return {key: row for key, row in load(path).items()
                if (args.dataset is None or row['dataset'] == args.dataset)
                and (args.language is None or row.get('language') == args.language)}

    print(json.dumps(summarize(read(args.run), read(args.baseline) if args.baseline else None, args.k,
                               compare_probes=args.compare_probes, compare_allocation=args.compare_allocation),
                     indent=2))


if __name__ == '__main__':
    main()
