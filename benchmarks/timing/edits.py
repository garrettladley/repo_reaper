"""Measure the first fresh lookup after each small edit on a private generated tree."""

import os
import subprocess
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import typer

from benchmarks.common.cli import BINARY, Runs, command, emit
from benchmarks.common.data import parse_json
from benchmarks.common.process import Sample, alternate, measurement, run

Scale = Literal['micro', 'small', 'medium', 'large', 'xl']


@dataclass(frozen=True)
class Args:
    binary: str
    baseline: str | None
    generator: str
    scale: Scale
    seed: int
    runs: int
    edits: int


def update(paths: Iterable[Path], version: int) -> None:
    # Each step changes the bytes even when a file toggles back to the same term.
    term = 'newneedle' if version % 2 else 'oldneedle'
    for path in paths:
        prior = path.stat() if path.exists() else None
        path.write_text(f'{term} version{version:08d}\n', encoding='ascii')
        if prior is not None:
            os.utime(path, ns=(prior.st_atime_ns, prior.st_mtime_ns))


def collect(args: Args, directory: Path) -> None:
    fixture = directory / 'fixture'
    subprocess.run([args.generator, str(fixture), args.scale, str(args.seed)], stdout=subprocess.DEVNULL, check=True)
    tree = fixture / 'tree'
    paths = [tree / f'edited{i:04d}.src' for i in range(args.edits)]
    (tree / 'fixed.src').write_bytes(b'oldneedle\n')
    update(paths, 0)
    lookup = ['--json', '-d', str(tree), 'oldneedle']
    commands = [
        [binary, '--index-dir', str(directory / f'index{i}'), *lookup]
        for i, binary in enumerate(binary for binary in (args.baseline, args.binary) if binary is not None)
    ]
    samples: list[list[Sample]] = [[] for _ in commands]
    for argv in commands:
        run(argv)
    # Exercise both appearance and disappearance. Time the following edits only.
    for step in (1, 2):
        update(paths, step)
        expected = subprocess.check_output([args.binary, *lookup])
        if len(parse_json(list[object], expected)) != (1 if step == 1 else min(10, args.edits + 1)):
            raise ValueError('unexpected reference matches')
        for argv in commands:
            if subprocess.check_output(argv) != expected:
                raise ValueError(f'{argv[0]} disagrees with a fresh search at step {step}')
    for turn in range(args.runs):
        update(paths, turn + 3)
        for i in alternate(range(len(commands)), turn):
            samples[i].append(run(commands[i]))
    for i, (argv, rows) in enumerate(zip(commands, samples, strict=True)):
        size = sum(p.stat().st_size for p in (directory / f'index{i}').rglob('*') if p.is_file())
        emit(
            dict(
                binary=argv[0],
                scale=args.scale,
                seed=args.seed,
                edits=args.edits,
                cache_bytes=size,
                **measurement(rows).dump(),
            )
        )


def main(
    binary: Annotated[str, typer.Option()] = str(BINARY),
    baseline: Annotated[str | None, typer.Option()] = None,
    generator: Annotated[str, typer.Option()] = 'target/release/repo-reaper-workload',
    scale: Annotated[Scale, typer.Option()] = 'medium',
    seed: Annotated[int, typer.Option()] = 1592642302,
    runs: Runs = 7,
    edits: Annotated[int, typer.Option(min=1)] = 1,
) -> None:
    args = Args(binary, baseline, generator, scale, seed, runs, edits)
    with tempfile.TemporaryDirectory(dir='target') as temp:
        collect(args, Path(temp))


app = command(main, __doc__)

if __name__ == '__main__':
    app()
