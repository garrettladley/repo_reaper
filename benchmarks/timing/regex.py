"""Measure ordered regex output under dense matches and large inputs."""

import hashlib
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Annotated, NamedTuple

import typer

from benchmarks.common.cli import BINARY, Runs, command, emit
from benchmarks.common.process import Command, interleave


class Workload(NamedTuple):
    name: str
    pattern: str
    files: int
    chunks: Sequence[bytes]
    matches: int


def warmup(command: Command) -> tuple[int, bytes]:
    digest = hashlib.sha256()
    count = 0
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        assert proc.stdout
        while chunk := proc.stdout.read(1 << 18):
            count += chunk.count(b'\n')
            digest.update(chunk)
        if proc.wait() != 0:
            raise RuntimeError(f'{command[0]} failed during regex warm-up')
    return count, digest.digest()


def workloads(oversized: bool) -> Iterator[Workload]:
    if not oversized:
        yield Workload('dense', '.', 48, (b'abc\n' * 8192,), 48 * 3 * 8192)
        yield Workload('large', 'needle', 32, (b'needle\n' + b'0123456789abcdef' * 65536,), 32)
        return
    # One literal crosses a 64 MiB boundary inside its first Unicode scalar.
    # Use bounded pieces so generating the workload also fits on small hosts.
    block = b'0123456789abcde\n' * 65536
    chunks = (block,) * 63 + (block[:-1] + b'\xce', b'\xb2needle\n')
    yield Workload('oversized-literal', 'βneedle', 2, chunks, 2)
    yield Workload('oversized-regex', 'βne+dle', 2, chunks, 2)


def main(
    binary: Annotated[str, typer.Option()] = str(BINARY),
    baseline: Annotated[str | None, typer.Option()] = None,
    runs: Runs = 7,
    oversized: Annotated[
        bool, typer.Option('--oversized', help='measure sparse matches past a 64 MiB read boundary')
    ] = False,
) -> None:
    for name, pattern, files, chunks, expected in workloads(oversized):
        with tempfile.TemporaryDirectory(dir='target') as directory:
            for index in range(files):
                with (Path(directory) / f'{index:02}.txt').open('wb') as file:
                    file.writelines(chunks)
            commands = [[path, '-d', directory, '-E', '-e', pattern] for path in (baseline, binary) if path is not None]
            responses = [warmup(argv) for argv in commands]
            if responses[0][0] != expected or len(set(responses)) != 1:
                raise ValueError(f'unexpected result count or changed output on {name} corpus')
            for argv, measures in zip(commands, interleave(commands, runs), strict=True):
                emit(
                    dict(
                        workload=name,
                        binary=argv[0],
                        files=files,
                        bytes=files * sum(map(len, chunks)),
                        matches=expected,
                        **measures.dump(),
                    )
                )


app = command(main, __doc__)

if __name__ == '__main__':
    app()
