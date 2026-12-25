"""Replay one ripgrep stream per issue through both versions of the ranked CLI."""

import argparse
import json
import os
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

from benchmarks.common.cli import BINARY, add_runs
from benchmarks.common.data import json_sha256
from benchmarks.common.process import Measurement, interleave
from benchmarks.issues import agent
from benchmarks.issues.corpus import task_dir
from benchmarks.issues.datasets import cases
from benchmarks.issues.models import Task, Transport

TIMEOUT = 90


class ReplayRow(Measurement):
    id: str
    transport: str
    binary: str
    bytes: int
    candidates: int
    input_hash: str


class Args(argparse.Namespace):
    binary: Path
    baseline: Path | None
    cache: Path
    runs: int
    transport: Transport
    ids: list[str]


def benchmark(cache: Path, task: Task, binaries: Sequence[Path], runs: int, transport: Transport) -> list[ReplayRow]:
    root = task_dir(cache, task) / 'tree'
    issue = task['issue']
    # Use one selector for both binaries. Neither command receives patch data.
    words = agent.suggest(binaries[-1], issue, TIMEOUT)
    option = '--paths0' if transport == 'paths' else '--stdin'
    commands = [[str(binary), option, '--json', '--lines', '21', '-n10', '--', issue] for binary in binaries]
    with tempfile.TemporaryFile(dir=cache) as stream:
        if transport == 'paths':
            candidates = len(agent.path_stream(root, words, stream, TIMEOUT)[0])
        else:
            candidates = len(agent.replay(root, words, stream, TIMEOUT)[0])
        if not candidates:
            raise ValueError(f'empty candidate pool for {task["id"]}')
        fd = stream.fileno()
        previous = Path.cwd()
        try:
            # ripgrep emits paths relative to its own working directory.
            os.chdir(root)
            outputs = []
            for command in commands:
                os.lseek(fd, 0, os.SEEK_SET)
                outputs.append(subprocess.check_output(command, stdin=fd, timeout=TIMEOUT))
            if any(output != outputs[0] for output in outputs):
                raise ValueError(f'rerankers disagree for {task["id"]}')
            measurements = interleave(commands, runs, fd)
        finally:
            os.chdir(previous)
        return [
            ReplayRow(
                id=task['id'],
                transport=transport,
                binary=str(path),
                bytes=os.fstat(fd).st_size,
                candidates=candidates,
                input_hash=json_sha256([issue, words]),
                **result,
            )
            for path, result in zip(binaries, measurements, strict=True)
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=BINARY)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--cache', type=Path, default=Path('target/swe'))
    add_runs(parser)
    parser.add_argument('--transport', choices=['lines', 'paths'], default='lines')
    parser.add_argument('ids', nargs='+')
    args = parser.parse_args(namespace=Args())
    binaries = [path.resolve() for path in (args.baseline, args.binary) if path]
    tasks = {task['id']: task for task in cases(args.cache)}
    for ident in args.ids:
        if ident not in tasks:
            parser.error(f'unknown instance {ident}')
        for row in benchmark(args.cache, tasks[ident], binaries, args.runs, args.transport):
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
