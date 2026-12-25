"""Compare fresh CLI searches, giving every repository one vote."""

import re
import statistics
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import typer

from benchmarks.common.cli import BINARY, Runs, command, emit, err
from benchmarks.common.data import Record, file_sha256, json_sha256, read_json, sha256
from benchmarks.common.process import Measurement, interleave
from benchmarks.issues.corpus import CORPUS_POLICY, isolated_environment, prepared_path, task_dir
from benchmarks.issues.models import Row, TreeSize
from benchmarks.issues.runs import load, representatives, validate


class SearchResult(Measurement):
    output_sha256: str


class Comparison(Record):
    repo: str
    baseline: SearchResult
    candidate: SearchResult


class RepoSample(Comparison):
    id: str
    base: str
    files: int
    bytes: int
    query_hash: str


class Ratio(Record):
    candidate_over_baseline: float
    faster_or_smaller: int
    worst_repo: str
    worst_ratio: float


class Source(TreeSize):
    """The part of a prepared input needed to repeat its searches."""

    queries: dict[str, str]


class Report(Record):
    baseline: str
    candidate: str
    query: str
    repositories: int
    ratios: dict[str, Ratio]
    samples: list[RepoSample]


Query = Literal['issue', 'literals', 'title']


@dataclass(frozen=True)
class Args:
    cache: Path
    binary: Path
    baseline: Path
    runs: int
    query: Query
    allow_output_change: bool


def ratios(samples: Sequence[Comparison]) -> dict[str, Ratio]:
    if not samples or len({s.repo for s in samples}) != len(samples):
        raise ValueError('expected one sample group per repository')
    result: dict[str, Ratio] = {}
    for key in ('ms', 'cpu_ms', 'rss_mib'):
        values = {s.repo: s.candidate.median[key] / s.baseline.median[key] for s in samples}
        worst = max(values, key=values.__getitem__)
        result[key] = Ratio(
            candidate_over_baseline=statistics.geometric_mean(values.values()),
            faster_or_smaller=sum(v < 1 for v in values.values()),
            worst_repo=worst,
            worst_ratio=values[worst],
        )
    return result


def measure(row: Row, args: Args, reverse: bool) -> RepoSample:
    if (
        not re.fullmatch('[0-9a-f]{40}', row.base)
        or not re.fullmatch('[a-zA-Z0-9_.-]+', row.id)
        or row.corpus_policy != CORPUS_POLICY
    ):
        raise ValueError('expected a direct run on an isolated corpus')
    dest = task_dir(args.cache, row)
    source = read_json(Source, prepared_path(dest, row))
    if (
        row.query_hash is None
        or json_sha256(source.queries) != row.query_hash
        or (row.files, row.bytes) != (source.files, source.bytes)
    ):
        raise ValueError('corpus or query mismatch')
    env = isolated_environment(dest)
    commands = [
        [str(binary), '-d', str(dest / 'tree'), '--', source.queries[args.query]]
        for binary in (args.baseline, args.binary)
    ]
    # Warm up both executables, check output outside the timed section.
    outputs = [subprocess.check_output(command, env=env) for command in commands]
    if not args.allow_output_change and outputs[0] != outputs[1]:
        raise ValueError(f'search output changed for {row.id}')
    order = -1 if reverse else 1
    stats = interleave(commands[::order], args.runs, env=env)[::order]
    baseline, candidate = [
        SearchResult(output_sha256=sha256(output), **result.dump())
        for result, output in zip(stats, outputs, strict=True)
    ]
    return RepoSample(
        repo=row.repo,
        id=row.id,
        base=row.base,
        files=row.files,
        bytes=row.bytes,
        query_hash=row.query_hash,
        baseline=baseline,
        candidate=candidate,
    )


def main(
    tasks: Annotated[Path, typer.Argument(help='direct run JSONL with persistent prepared trees')],
    baseline: Annotated[Path, typer.Option()],
    cache: Annotated[Path, typer.Option()] = Path('target/swe'),
    binary: Annotated[Path, typer.Option()] = BINARY,
    runs: Runs = 7,
    query: Annotated[Query, typer.Option()] = 'issue',
    allow_output_change: Annotated[
        bool,
        typer.Option('--allow-output-change', help='compare versions with intentionally different rankers or formats'),
    ] = False,
) -> None:
    args = Args(cache, binary, baseline, runs, query, allow_output_change)
    rows = load(tasks)
    validate(rows)
    samples: list[RepoSample] = []
    for i, row in enumerate(representatives(rows.values())):
        sample = measure(row, args, i % 2 == 1)
        samples.append(sample)
        err.print(row.repo, *(round(result.median['ms'], 2) for result in (sample.baseline, sample.candidate)))
    emit(
        Report(
            baseline=file_sha256(baseline),
            candidate=file_sha256(binary),
            query=query,
            repositories=len(samples),
            ratios=ratios(samples),
            samples=samples,
        )
    )


app = command(main, __doc__)

if __name__ == '__main__':
    app()
