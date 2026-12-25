"""Compare persistent index formats with a separate empty cache per binary."""

import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Annotated

import typer

from benchmarks.common.cli import Runs, command, emit
from benchmarks.common.data import sha256
from benchmarks.common.process import Measurement, interleave


class CacheRow(Measurement):
    binary: str
    directory: str
    query: str
    mode: str
    disk_bytes: int
    output_sha256: str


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
        batch = [argv for _, group in stage for argv in group]
        for argv in batch:
            if subprocess.check_output(argv) != expected:
                raise ValueError(f'{argv[0]} changed ranked output')
        results = interleave(batch, runs)
        if stage is warm and before != [fingerprint(path) for path in indices]:
            raise ValueError('warm queries rewrote a snapshot')
        modes = [mode for mode, group in stage for _ in group]
        for i, (mode, argv, result) in enumerate(zip(modes, batch, results, strict=True)):
            yield CacheRow(
                binary=argv[0],
                directory=str(source),
                query=query,
                mode=mode,
                disk_bytes=indices[i % len(indices)].stat().st_size,
                output_sha256=sha256(expected),
                **result.dump(),
            )


def main(
    ctx: typer.Context,
    binary: Annotated[str, typer.Argument()],
    directory: Annotated[Path, typer.Argument()],
    query: Annotated[str, typer.Argument()],
    baseline: Annotated[str | None, typer.Option()] = None,
    frozen: Annotated[
        bool, typer.Option('--frozen', help='interleave --frozen-index and validating reads of the same snapshot')
    ] = False,
    runs: Runs = 7,
) -> None:
    binaries = [path for path in (baseline, binary) if path is not None]
    with tempfile.TemporaryDirectory(dir='target') as scratch:
        if Path(scratch).resolve().is_relative_to(directory.resolve()):
            ctx.fail('use a source directory outside the scratch cache')
        for row in measure(binaries, directory, query, runs, Path(scratch), frozen):
            emit(row, flush=True)


app = command(main, __doc__)

if __name__ == '__main__':
    app()
