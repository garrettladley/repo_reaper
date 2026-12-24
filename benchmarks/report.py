#!/usr/bin/env python3
"""Summarize paired retrieval results. Resample whole repositories, never individual queries."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics

from issues import metrics
from passages import score_spans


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
    groups = [(sum(values), len(values)) for values in deltas.values()]
    estimates = []
    for _ in range(2000):
        draw = rng.choices(groups, k=len(groups))
        estimates.append(sum(s for s, _ in draw) / sum(n for _, n in draw))
    estimates.sort()
    return [estimates[50], estimates[1949]]


def means(values):
    return {key: statistics.mean(v[key] for v in values) for key in values[0]}


def paired(rows, current, previous, key):
    deltas = defaultdict(list)
    wins = losses = 0
    for (ident, row), score in zip(rows.items(), current):
        delta = score[key] - previous[ident][key]
        deltas[row['repo']].append(delta)
        wins += int(delta > 0)
        losses += int(delta < 0)
    return {key + '_delta': statistics.mean(d for v in deltas.values() for d in v),
            key + '_delta_ci95': interval(deltas), 'wins': wins, 'losses': losses}


def passages(rows, k):
    sample = next(iter(rows.values()))
    if not all(row['lines'] == sample['lines'] for row in rows.values()):
        raise ValueError('different passage budgets')
    summary = {'lines': sample['lines'],
               'edits': sum(len(edits) for row in rows.values() for edits in row['edits'].values())}
    for query, sources in sample['windows'].items():
        def scores(row, source):
            return score_spans(row['ranked'][query], row['windows'][query][source], row['edits'], k)
        variants = {source: {ident: scores(row, source) for ident, row in rows.items()}
                    for source in sources}
        result = {key: means(list(values.values())) for key, values in variants.items()}
        for source in variants.keys() - {'rr'}:
            result['rr_vs_' + source] = paired(rows, variants['rr'].values(), variants[source], 'edit_recall')
        summary[query] = result
    return summary


def summarize(rows, baseline=None, k=10):
    if baseline is not None:
        if rows.keys() != baseline.keys():
            raise ValueError('different task sets')
        for ident, row in rows.items():
            if any(row[key] != baseline[ident][key] for key in
                   ('dataset', 'base', 'relevant', 'files', 'bytes', 'missing', 'query_hash')):
                raise ValueError(f'different input for {ident}')
    summary = {
        'tasks': len(rows), 'repositories': len({row['repo'] for row in rows.values()}),
        'excluded_targets': sum(len(row['missing']) for row in rows.values()),
        'targets': sum(len(row['relevant']) for row in rows.values()),
        'mean_rg_candidates': statistics.mean(row['candidates'] for row in rows.values()),
        'rg_uncapped_recall': statistics.mean(row['candidate_hits'] / len(row['relevant']) for row in rows.values()),
        'seconds': sum(row['seconds'] for row in rows.values()),
        'k': k,
    }
    if 'windows' in next(iter(rows.values())):
        summary['passages'] = passages(rows, k)
    for query in next(iter(rows.values()))['ranked']:
        def values(row):
            return metrics(row['ranked'][query], row['relevant'], k)
        current = [values(row) for row in rows.values()]
        aggregate = means(current)
        if baseline is not None and all(query in row['ranked'] for row in baseline.values()):
            previous = {ident: values(row) for ident, row in baseline.items()}
            aggregate.update(paired(rows, current, previous, 'recall'))
        summary[query] = aggregate
    if 'agent' in summary:
        sources = {row.get('probes', 'fixed') for row in rows.values()}
        if len(sources) != 1:
            raise ValueError('mixed probe sources')
        summary['probes'] = sources.pop()
        def compare(query):
            return {ident: metrics(row['ranked'][query], row['relevant'], k)
                    for ident, row in rows.items()}
        summary['reranking'] = paired(rows, compare('agent').values(), compare('count'), 'recall')
        summary['rg_seconds'] = sum(v['rg_seconds'] for v in rows.values())
        summary['rerank_seconds'] = sum(v['rerank_seconds'] for v in rows.values())
        summary['suggest_seconds'] = sum(v.get('suggest_seconds', 0.0) for v in rows.values())
        def candidates(row, i):
            steps = row['candidate_counts']
            return steps[min(i, len(steps) - 1)] if steps else 0
        summary['candidate_funnel'] = [statistics.mean(candidates(v, i) for v in rows.values())
                                       for i in range(3)]
        active = {ident: v for ident, v in rows.items() if v['candidate_counts']}
        summary['tasks_with_probes'] = len(active)
        if active and len(active) < len(rows):
            summary['given_probes'] = {
                query: means([values for ident, values in compare(query).items() if ident in active])
                for query in ('agent', 'count')}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--dataset', choices=['verified', 'multi'])
    parser.add_argument('-k', type=int, choices=range(1, 11), default=10)
    args = parser.parse_args()

    def read(path):
        return {key: row for key, row in load(path).items()
                if args.dataset is None or row['dataset'] == args.dataset}

    print(json.dumps(summarize(read(args.run), read(args.baseline) if args.baseline else None, args.k),
                     indent=2))


if __name__ == '__main__':
    main()
