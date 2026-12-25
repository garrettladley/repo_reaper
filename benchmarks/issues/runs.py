"""Load completed runs and check that their rows can be compared."""

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import TypedDict

from benchmarks.common.data import read_jsonl
from benchmarks.issues.models import Row

Rows = Mapping[str, Row]


class SizedTree(TypedDict):
    repo: str
    id: str
    bytes: int


def load(path: Path) -> dict[str, Row]:
    rows: dict[str, Row] = {}
    for row in read_jsonl(Row, path):
        if row['id'] in rows:
            raise ValueError(f'duplicate task {row["id"]}')
        rows[row['id']] = row
    if not rows:
        raise ValueError('empty run')
    return rows


def run_settings(row: Row) -> tuple[object, ...]:
    return (
        row.get('binary'),
        row.get('algo'),
        row.get('split'),
        row.get('mode'),
        row.get('corpus_policy'),
        row.get('probes'),
        row['dataset'] == 'atlas',
        'windows' in row,
    )


def validate(rows: Rows) -> None:
    if not rows:
        raise ValueError('no tasks in the requested subset')
    first = next(iter(rows.values()))
    for ident, row in rows.items():
        ranked = row['ranked']
        if run_settings(row) != run_settings(first):
            raise ValueError(f'mixed run settings for {ident}')
        if ranked.keys() != first['ranked'].keys():
            raise ValueError(f'mixed query types for {ident}')
        if not row['relevant'] or any(len(paths) > 10 or len(set(paths)) != len(paths) for paths in ranked.values()):
            raise ValueError(f'invalid labels or ranking for {ident}')
        if 'agent' in ranked:
            steps = row['candidate_counts']
            count = row['candidates']
            if (
                len(steps) > 3
                or steps != sorted(steps)
                or any(n < 0 for n in steps)
                or (steps[-1] if steps else 0) != count
                or any(len(paths) > count for paths in ranked.values())
                or not 0 <= row['candidate_hits'] <= min(count, len(row['relevant']))
            ):
                raise ValueError(f'inconsistent probe counts for {ident}')
        if 'first_probe' in ranked and (
            row.get('probe_count') not in range(4)
            or (not row['probe_count'] and (row['candidates'] or any(ranked.values())))
        ):
            raise ValueError(f'inconsistent direct probe session for {ident}')


def validate_pair(rows: Rows, baseline: Rows, compare_probes: bool = False) -> None:
    """Require the same tasks and inputs. Agent sessions may differ in their probes on request."""
    if rows.keys() != baseline.keys():
        raise ValueError('different task sets')
    validate(baseline)
    for ident, row in rows.items():
        old = baseline[ident]
        if row.get('corpus_policy') != old.get('corpus_policy'):
            raise ValueError(f'different corpus policy for {ident}')
        if inputs(row) != inputs(old):
            raise ValueError(f'different input for {ident}')
        if compare_probes:
            if (
                row.get('mode') != 'agent'
                or old.get('mode') != 'agent'
                or row.get('issue_hash') in (None, '')
                or row['issue_hash'] != old.get('issue_hash')
                or row.get('transport', 'lines') != old.get('transport', 'lines')
                or row.get('context') != old.get('context')
            ):
                raise ValueError(f'different issue or search protocol for {ident}')
        elif row['query_hash'] != old['query_hash']:
            raise ValueError(f'different query for {ident}')
        if row['ranked'].keys() != old['ranked'].keys():
            raise ValueError(f'different query types for {ident}')


def inputs(row: Row) -> tuple[object, ...]:
    return (row['repo'], row['dataset'], row['base'], row['relevant'], row['files'], row['bytes'], row['missing'])


def representatives[Sized: SizedTree](rows: Iterable[Sized]) -> Iterator[Sized]:
    """Use the upper median tree by size, with a fixed tie break independent of rankings."""
    groups: defaultdict[str, list[Sized]] = defaultdict(list)
    for row in rows:
        groups[row['repo']].append(row)
    for repo in sorted(groups):
        group = sorted(groups[repo], key=lambda row: (row['bytes'], row['id']))
        yield group[len(group) // 2]
