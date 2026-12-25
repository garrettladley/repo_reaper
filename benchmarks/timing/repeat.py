"""Compare independent CLI invocations with a streamed batch over the same checkout."""

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Annotated

import typer

from benchmarks.common.cli import Runs, command, emit
from benchmarks.common.data import encode_jsonl
from benchmarks.common.process import Command, Sample, alternate, interleave, measurement, run
from benchmarks.generated.fixture import load_fixture, search_bank


def series(commands: list[Command]) -> Sample:
    """Add up the time of consecutive processes and take their largest peak RSS."""
    rows = [run(command) for command in commands]
    return {key: (max if key == 'rss_mib' else sum)(row[key] for row in rows) for key in rows[0]}


def main(
    ctx: typer.Context,
    binary: Annotated[str, typer.Argument()],
    evaluation: Annotated[Path, typer.Argument()],
    count: Annotated[int, typer.Option(min=1)] = 16,
    runs: Runs = 5,
    index_dir: Annotated[str | None, typer.Option()] = None,
    files: Annotated[bool, typer.Option('--files')] = False,
    regex: Annotated[bool, typer.Option('--regex')] = False,
    baseline: Annotated[
        str | None, typer.Option(help='time two batch implementations against one scan reference')
    ] = None,
) -> None:
    if regex and (index_dir is not None or files):
        ctx.fail('--index-dir and --files are ranked options')
    fixture = load_fixture(evaluation)
    available = search_bank(fixture, regex)
    if count > len(available):
        ctx.fail('expected enough queries')
    queries = available[:count]
    base = [
        binary,
        *(['regex'] if regex else []),
        '--json',
        '-d',
        fixture.local_root,
        *(['--index-dir', index_dir] if index_dir is not None else []),
        *(['--files'] if files else []),
    ]
    individual = [[*base, '--', text] for text in queries]
    batch = [*base, '--batch']
    commands = [[baseline, *batch[1:]], batch] if baseline is not None else [batch]
    # Check identical output during the discarded warmup. The workload uses
    # declaration queries with nonempty answers, so every child must succeed.
    expected = b''.join(subprocess.check_output(argv) for argv in individual)
    with tempfile.TemporaryFile() as source:
        source.write(encode_jsonl(queries))
        fd = source.fileno()
        for argv in commands:
            source.seek(0)
            if subprocess.check_output(argv, stdin=source) != expected:
                raise ValueError('batch responses differed from independent searches')
        if baseline is not None:
            for argv, measures in zip(commands, interleave(commands, runs, fd), strict=True):
                emit(dict(mode='batch', queries=count, command=argv, **measures.dump()))
            return
        samples: dict[str, list[Sample]] = {'individual': [], 'batch': []}
        for turn in range(runs):
            for label in alternate(list(samples), turn):
                os.lseek(fd, 0, os.SEEK_SET)
                samples[label].append(series(individual) if label == 'individual' else run(batch, fd))
    for label, rows in samples.items():
        emit(dict(mode=label, queries=count, command=base, **measurement(rows).dump()))


app = command(main, __doc__)

if __name__ == '__main__':
    app()
