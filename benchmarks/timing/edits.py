"""Measure the first fresh lookup after each small edit on a private generated tree."""

import argparse
import json
import os
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path

from benchmarks.common.cli import BINARY, add_runs, positive
from benchmarks.common.data import parse_json
from benchmarks.common.process import Sample, alternate, measurement, run


class Args(argparse.Namespace):
    binary: str
    baseline: str | None
    generator: str
    scale: str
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
    for command in commands:
        run(command)
    # Exercise both appearance and disappearance. Time the following edits only.
    for step in (1, 2):
        update(paths, step)
        expected = subprocess.check_output([args.binary, *lookup])
        if len(parse_json(list[object], expected)) != (1 if step == 1 else min(10, args.edits + 1)):
            raise ValueError('unexpected reference matches')
        for command in commands:
            if subprocess.check_output(command) != expected:
                raise ValueError(f'{command[0]} disagrees with a fresh search at step {step}')
    for turn in range(args.runs):
        update(paths, turn + 3)
        for i in alternate(range(len(commands)), turn):
            samples[i].append(run(commands[i]))
    for i, (command, rows) in enumerate(zip(commands, samples, strict=True)):
        size = sum(p.stat().st_size for p in (directory / f'index{i}').rglob('*') if p.is_file())
        print(
            json.dumps(
                dict(
                    binary=command[0],
                    scale=args.scale,
                    seed=args.seed,
                    edits=args.edits,
                    cache_bytes=size,
                    **measurement(rows),
                )
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', default=str(BINARY))
    parser.add_argument('--baseline')
    parser.add_argument('--generator', default='target/release/repo-reaper-workload')
    parser.add_argument('--scale', choices=('micro', 'small', 'medium', 'large', 'xl'), default='medium')
    parser.add_argument('--seed', type=int, default=1592642302)
    add_runs(parser)
    parser.add_argument('--edits', type=positive, default=1)
    args = parser.parse_args(namespace=Args())
    with tempfile.TemporaryDirectory(dir='target') as temp:
        collect(args, Path(temp))


if __name__ == '__main__':
    main()
