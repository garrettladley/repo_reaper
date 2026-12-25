"""Compare persistent index formats with a separate empty cache per binary."""

import argparse
import json
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path

from benchmarks.common.cli import add_runs
from benchmarks.common.data import sha256
from benchmarks.common.process import Measurement, interleave


class CacheRow(Measurement):
    binary: str
    directory: str
    query: str
    mode: str
    disk_bytes: int
    output_sha256: str


class Args(argparse.Namespace):
    binary: str
    directory: Path
    query: str
    baseline: str | None
    frozen: bool
    runs: int


def fingerprint(index: Path) -> tuple[int, int, int]:
    info = index.stat()
    return info.st_ino, info.st_mtime_ns, info.st_size


def measure(
    binaries: Sequence[str], source: Path, query: str, runs: int, directory: Path, frozen: bool = False
) -> Iterator[CacheRow]:
    indices = [directory / str(i) / 'ranked.rr' for i in range(len(binaries))]
    lookup = ['--json', '-d', str(source), '--', query]

    def commands(*flags: str) -> list[list[str]]:
        return [
            [binary, *flags, '--index-dir', str(index.parent), *lookup]
            for binary, index in zip(binaries, indices, strict=True)
        ]

    expected = subprocess.check_output([binaries[0], *lookup])
    warm = [('warm', commands()), *([('frozen', commands('--frozen-index'))] if frozen else [])]
    for stage in ([('rebuild', commands('--reindex'))], warm):
        before = [fingerprint(path) for path in indices] if stage is warm else []
        batch = [command for _, group in stage for command in group]
        for command in batch:
            if subprocess.check_output(command) != expected:
                raise ValueError(f'{command[0]} changed ranked output')
        results = interleave(batch, runs)
        if stage is warm and before != [fingerprint(path) for path in indices]:
            raise ValueError('warm queries rewrote a snapshot')
        modes = [mode for mode, group in stage for _ in group]
        for i, (mode, command, result) in enumerate(zip(modes, batch, results, strict=True)):
            yield CacheRow(
                binary=command[0],
                directory=str(source),
                query=query,
                mode=mode,
                disk_bytes=indices[i % len(indices)].stat().st_size,
                output_sha256=sha256(expected),
                **result,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary')
    parser.add_argument('directory', type=Path)
    parser.add_argument('query')
    parser.add_argument('--baseline')
    parser.add_argument(
        '--frozen', action='store_true', help='interleave --frozen-index and validating reads of the same snapshot'
    )
    add_runs(parser)
    args = parser.parse_args(namespace=Args())
    binaries = [binary for binary in (args.baseline, args.binary) if binary is not None]
    with tempfile.TemporaryDirectory(dir='target') as scratch:
        if Path(scratch).resolve().is_relative_to(args.directory.resolve()):
            parser.error('use a source directory outside the scratch cache')
        for row in measure(binaries, args.directory, args.query, args.runs, Path(scratch), args.frozen):
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
