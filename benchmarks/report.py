#!/usr/bin/env python3
"""Summarize paired retrieval results. Resample whole repositories, never individual queries."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics

from issues import metrics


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
    for query in next(iter(rows.values()))['ranked']:
        def values(row):
            return metrics(row['ranked'][query], row['relevant'], k)
        current = [values(row) for row in rows.values()]
        aggregate = {key: statistics.mean(result[key] for result in current) for key in current[0]}
        if baseline is not None:
            deltas = defaultdict(list)
            wins = losses = 0
            for (ident, row), score in zip(rows.items(), current):
                delta = score['recall'] - values(baseline[ident])['recall']
                deltas[row['repo']].append(delta)
                wins += int(delta > 0)
                losses += int(delta < 0)
            aggregate.update(recall_delta=statistics.mean(d for v in deltas.values() for d in v),
                             recall_delta_ci95=interval(deltas), wins=wins, losses=losses)
        summary[query] = aggregate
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
