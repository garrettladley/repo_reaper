"""File retrieval metrics shared by the issue and generated suites."""

import math
import statistics
from collections.abc import Collection, Iterable, Sequence

Scores = dict[str, float]


def metrics(ranked: Sequence[str], relevant: Iterable[str], k: int) -> Scores:
    remaining = set(relevant)
    if k <= 0 or not remaining:
        raise ValueError('expected positive cutoff and at least one target')
    gold = len(remaining)
    hits = []
    for rank, path in enumerate(ranked[:k], 1):
        if path in remaining:
            hits.append(rank)
            remaining.remove(path)

    def gain(ranks: Iterable[int]) -> float:
        return sum(1 / math.log2(rank + 1) for rank in ranks)

    return {
        'hit': float(bool(hits)),
        'precision': len(hits) / k,
        'recall': len(hits) / gold,
        'f1': 2 * len(hits) / (k + gold),
        'mrr': 1 / hits[0] if hits else 0.0,
        'map': sum(n / rank for n, rank in enumerate(hits, 1)) / gold,
        'ndcg': gain(hits) / gain(range(1, min(k, gold) + 1)),
    }


def means(rows: Collection[Scores]) -> Scores:
    return {key: statistics.mean(row[key] for row in rows) for key in next(iter(rows))}
