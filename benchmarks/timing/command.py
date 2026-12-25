"""Time a command, optionally against a baseline binary with the same arguments."""
import argparse
import json
from pathlib import Path
from typing import Optional

from benchmarks.common.cli import add_runs
from benchmarks.common.process import Measurement, interleave


class Args(argparse.Namespace):
    runs: int
    baseline: Optional[str]
    input: Optional[Path]
    first_byte: bool
    command: list[str]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_runs(parser)
    parser.add_argument('--baseline', help='interleave this binary using the same arguments')
    parser.add_argument('--input', type=Path, help='rewind this file before each process reads stdin')
    parser.add_argument('--first-byte', action='store_true', help='time first stdout byte via a pipe')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(namespace=Args())
    if not args.command:
        parser.error('expected a command')
    commands = [args.command]
    if args.baseline:
        commands.insert(0, [args.baseline, *args.command[1:]])

    def samples(fd: Optional[int] = None) -> list[Measurement]:
        interleave(commands, 1, fd, args.first_byte)
        return interleave(commands, args.runs, fd, args.first_byte)

    if args.input:
        with args.input.open('rb') as stream:
            results = samples(stream.fileno())
    else:
        results = samples()
    for command, measures in zip(commands, results):
        print(json.dumps(dict(command=command, **measures)))


if __name__ == '__main__':
    main()
