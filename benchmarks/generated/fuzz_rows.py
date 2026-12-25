"""Load perf_fuzz JSONL, check its rows and reconstruct the commands that made them."""

import re
import shlex
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Literal

from pydantic import ConfigDict

from benchmarks.common.data import Record, parse_json

CUMULATIVE = ('file', 'passage', 'line')
FINISHED = re.compile(r'^(\d+) pairs checked, (\d+) timing candidates in ', re.MULTILINE)


class Timing(Record):
    stage: str
    large_ns: int
    normalized_growth: float


class Action(Record):
    """One scripted search. Older rows omit availability and some cumulative scores."""

    mode: str
    files: int
    first_relevant: int | None
    precision: float
    recall: float
    f1: float
    issued: bool | None = None
    cumulative_recall: float | None = None
    cumulative_span_recall: float | None = None
    cumulative_focus_recall: float | None = None


class FuzzRow(Record):
    # Properties of the generated input
    suite: Literal['ir', 'agent']
    seed: int
    id: int
    kind: str
    language: str
    bytes: tuple[int, int]
    files: int
    targets: int
    mode: str
    k: int
    query_bytes: int
    pattern_bytes: int
    regex_hits: int
    digest: str
    # Settings and results of this run
    samples: int
    factor: int
    floor_us: int
    slow_us: int
    ranked: int
    actions: list[Action]
    timings: list[Timing]
    growth: list[str]
    slow: list[str]
    # Older rows omit these
    deep: bool | None = None
    capture: str | None = None
    literal_ranks: list[int] | None = None


class Settings(Record):
    """Everything that must match before rows are summarized or timed together."""

    model_config = ConfigDict(frozen=True)

    suite: str
    mode: str
    k: int
    bytes: tuple[int, int]
    deep: bool
    samples: int
    factor: int
    floor_us: int
    slow_us: int
    check_only: bool
    gated: bool | None


FuzzRows = Mapping[str, FuzzRow]


def recall(action: Action) -> dict[str, float | None]:
    """Cumulative recall of files, excerpts and selected lines."""
    return {
        'file': action.cumulative_recall,
        'passage': action.cumulative_span_recall,
        'line': action.cumulative_focus_recall,
    }


def has_alarm(row: FuzzRow) -> bool:
    return bool(row.growth or row.slow)


def validate(row: FuzzRow) -> None:
    if not row.timings and has_alarm(row):
        raise ValueError('timing alarm without timings')
    actions = row.actions
    if bool(actions) != (row.suite == 'agent'):
        raise ValueError('suite and actions disagree')
    if len({action.has('issued') for action in actions}) > 1:
        raise ValueError('availability recorded for only some searches')
    credit = [0.0] * len(CUMULATIVE)
    for action in actions:
        before, credit = credit, [value or 0.0 for value in recall(action).values()]
        if action.issued is False and (action.files or action.first_relevant is not None or credit != before):
            raise ValueError('credit for a search that was not issued')
    ranks = row.literal_ranks
    if (
        ranks is not None
        and ranks
        and (len(ranks) > row.targets or ranks != sorted(set(ranks)) or not 1 <= ranks[0] <= ranks[-1] <= row.ranked)
    ):
        raise ValueError('invalid literal ranks')


def load(path: Path) -> dict[str, FuzzRow]:
    rows: dict[str, FuzzRow] = {}
    for number, line in enumerate(path.read_text().splitlines(), 1):
        try:
            row = parse_json(FuzzRow, line, 'row')
            validate(row)
            if row.digest in rows:
                raise ValueError(f'duplicate input {row.digest}')
        except ValueError as error:
            raise ValueError(f'{path}:{number}: {error}') from error
        rows[row.digest] = row
    return rows


def completion(rows: FuzzRows, logs: Iterable[Path]) -> list[str]:
    """Return problems found by checking stderr against the completed rows."""
    problems: list[str] = []
    checked = flagged = 0
    for path in logs:
        text = path.read_text()
        found = FINISHED.findall(text)
        if len(found) != 1:
            errors = [line for line in text.splitlines() if line.startswith('Error:')]
            problems.append(f'{path}: ' + ('; '.join(errors) or f'{len(found)} completion lines, expected 1'))
            continue
        checked += int(found[0][0])
        flagged += int(found[0][1])
    alarms = sum(map(has_alarm, rows.values()))
    if not problems and (checked, flagged) != (len(rows), alarms):
        problems.append(f'logs report {checked} cases and {flagged} alarms, JSONL has {len(rows)} and {alarms}')
    return problems


def is_deep(row: FuzzRow) -> bool:
    # Older rows omit the setting, but only a deep run times complete builds.
    return bool(row.deep) or any(timing.stage == 'build' for timing in row.timings)


def is_gated(row: FuzzRow) -> bool | None:
    return row.actions[0].has('issued') if row.actions else None


def settings(row: FuzzRow) -> Settings:
    return Settings(
        suite=row.suite,
        mode=row.mode,
        k=row.k,
        bytes=row.bytes,
        deep=is_deep(row),
        samples=row.samples,
        factor=row.factor,
        floor_us=row.floor_us,
        slow_us=row.slow_us,
        check_only=not row.timings,
        gated=is_gated(row),
    )


def replay(row: FuzzRow) -> str:
    command = ['cargo', 'run', '--release', '-p', 'repo-reaper-core', '--example', 'perf_fuzz', '--']
    capture = '' if row.capture is None else row.capture
    if capture:
        command += ['--replay', capture]
    else:
        # This depends on the generator being unchanged. Verify the digest.
        small, large = row.bytes
        command += [
            '--suite',
            row.suite,
            '--seed',
            str(row.seed),
            '--start',
            str(row.id),
            '--cases',
            '1',
            '--small',
            str(small),
            '--large',
            str(large),
            '--top-n',
            str(row.k),
        ]
        command += ['--fields'] if row.mode == 'Ranked' else []
    command += [
        '--samples',
        str(row.samples),
        '--factor',
        str(row.factor),
        '--floor-us',
        str(row.floor_us),
        '--slow-us',
        str(row.slow_us),
    ]
    return shlex.join(command + (['--deep'] if is_deep(row) else []))
