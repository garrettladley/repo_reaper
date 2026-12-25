"""Load completed runs and check that their rows can be compared."""

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Protocol

from benchmarks.common.data import Record, read_jsonl
from benchmarks.issues.models import Row

Rows = Mapping[str, Row]


class Sized(Protocol):
    """Any row that names its repository, its task and the size of its tree."""

    @property
    def repo(self) -> str: ...

    @property
    def id(self) -> str: ...

    @property
    def bytes(self) -> int: ...


class SizedTree(Record):
    """The smallest row that representatives accepts."""

    repo: str
    id: str
    bytes: int


def load(path: Path) -> dict[str, Row]:
    rows: dict[str, Row] = {}
    for row in read_jsonl(Row, path):
        if row.id in rows:
            raise ValueError(f'duplicate task {row.id}')
        rows[row.id] = row
    if not rows:
        raise ValueError('empty run')
    return rows


def transport(row: Row) -> str:
    return 'lines' if row.transport is None else row.transport


def run_settings(row: Row) -> tuple[object, ...]:
    return (
        row.binary,
        row.algo,
        row.split,
        row.mode,
        row.corpus_policy,
        row.probes,
        row.dataset == 'atlas',
        row.windows is not None,
    )


def consistent_probes(row: Row) -> bool:
    """Check that agent probes widen the candidates step by step up to the reported count."""
    steps = row.candidate_counts
    count = row.candidates
    return (
        steps is not None
        and len(steps) <= 3
        and steps == sorted(steps)
        and all(n >= 0 for n in steps)
        and (steps[-1] if steps else 0) == count
        and all(len(paths) <= count for paths in row.ranked.values())
        and 0 <= row.candidate_hits <= min(count, len(row.relevant))
    )


def validate(rows: Rows) -> None:
    if not rows:
        raise ValueError('no tasks in the requested subset')
    first = next(iter(rows.values()))
    for ident, row in rows.items():
        ranked = row.ranked
        if run_settings(row) != run_settings(first):
            raise ValueError(f'mixed run settings for {ident}')
        if ranked.keys() != first.ranked.keys():
            raise ValueError(f'mixed query types for {ident}')
        if not row.relevant or any(len(paths) > 10 or len(set(paths)) != len(paths) for paths in ranked.values()):
            raise ValueError(f'invalid labels or ranking for {ident}')
        if 'agent' in ranked and not consistent_probes(row):
            raise ValueError(f'inconsistent probe counts for {ident}')
        if 'first_probe' in ranked and (
            row.probe_count not in range(4) or (row.probe_count == 0 and (row.candidates or any(ranked.values())))
        ):
            raise ValueError(f'inconsistent direct probe session for {ident}')


def same_protocol(row: Row, old: Row) -> bool:
    """Agent sessions for the same issue, searched with the same transport and context."""
    return (
        row.mode == 'agent'
        and old.mode == 'agent'
        and row.issue_hash not in (None, '')
        and row.issue_hash == old.issue_hash
        and transport(row) == transport(old)
        and row.context == old.context
    )


def validate_pair(rows: Rows, baseline: Rows, compare_probes: bool = False) -> None:
    """Require the same tasks and inputs. Agent sessions may differ in their probes on request."""
    if rows.keys() != baseline.keys():
        raise ValueError('different task sets')
    validate(baseline)
    for ident, row in rows.items():
        old = baseline[ident]
        if row.corpus_policy != old.corpus_policy:
            raise ValueError(f'different corpus policy for {ident}')
        if inputs(row) != inputs(old):
            raise ValueError(f'different input for {ident}')
        if compare_probes and not same_protocol(row, old):
            raise ValueError(f'different issue or search protocol for {ident}')
        if not compare_probes and row.query_hash != old.query_hash:
            raise ValueError(f'different query for {ident}')
        if row.ranked.keys() != old.ranked.keys():
            raise ValueError(f'different query types for {ident}')


def inputs(row: Row) -> tuple[object, ...]:
    return (row.repo, row.dataset, row.base, row.relevant, row.files, row.bytes, row.missing)


def representatives[T: Sized](rows: Iterable[T]) -> Iterator[T]:
    """Use the upper median tree by size, with a fixed tie break independent of rankings."""
    groups: defaultdict[str, list[T]] = defaultdict(list)
    for row in rows:
        groups[row.repo].append(row)
    for repo in sorted(groups):
        group = sorted(groups[repo], key=lambda row: (row.bytes, row.id))
        yield group[len(group) // 2]
