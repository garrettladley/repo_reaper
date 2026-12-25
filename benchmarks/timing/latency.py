"""Measure complete first and subsequent responses over real CLI pipes."""

import statistics
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, NamedTuple

import typer

from benchmarks.common.cli import BINARY, Runs, command, emit
from benchmarks.common.data import encode_jsonl, parse_json, sha256
from benchmarks.common.process import Command, alternate, check_search
from benchmarks.generated.fixture import load_fixture, search_bank


class Response(NamedTuple):
    digest: str
    size: int
    hits: int


def reference(command: Command) -> Response:
    proc = subprocess.run(command, stdout=subprocess.PIPE, check=False)
    found = check_search(proc, 'single query')
    if not proc.stdout.endswith(b'\n') or proc.stdout.count(b'\n') != 1:
        raise ValueError('expected a single JSON response')
    hits = parse_json(list[object], proc.stdout)
    if bool(hits) != found:
        raise ValueError('inconsistent response status')
    return Response(sha256(proc.stdout), len(proc.stdout), len(hits))


def session(command: Command, payload: Sequence[bytes], expected: Sequence[Response]) -> list[float]:
    # Send one request at a time. Include process launch in first-response
    # latency and stop the clock at the last byte of each complete response.
    intervals = []
    start = time.perf_counter_ns()
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        assert proc.stdin and proc.stdout
        try:
            for index, (record, response) in enumerate(zip(payload, expected, strict=True)):
                if index:
                    start = time.perf_counter_ns()
                proc.stdin.write(record)
                proc.stdin.flush()
                data = proc.stdout.readline(response.size + 1)
                intervals.append((time.perf_counter_ns() - start) / 1e6)
                if len(data) != response.size or sha256(data) != response.digest:
                    raise ValueError(f'response {index + 1} differs from the direct search')
            proc.stdin.close()
            if proc.stdout.read(1) or proc.wait(timeout=60):
                raise ValueError('trailing output or nonzero batch exit')
        finally:
            if proc.poll() is None:
                proc.kill()
    return intervals


def main(
    ctx: typer.Context,
    queries: Annotated[list[str] | None, typer.Argument()] = None,
    binary: Annotated[str, typer.Option()] = str(BINARY),
    baseline: Annotated[list[str] | None, typer.Option()] = None,
    runs: Runs = 7,
    regex: Annotated[bool, typer.Option('--regex')] = False,
    files: Annotated[bool, typer.Option('--files')] = False,
    index_dir: Annotated[str | None, typer.Option()] = None,
    count: Annotated[int | None, typer.Option(min=1)] = None,
    evaluation: Annotated[Path | None, typer.Option()] = None,
    directory: Annotated[str | None, typer.Option()] = None,
) -> None:
    baseline = baseline or []
    queries = queries or []
    if evaluation is None and directory is None:
        ctx.fail('one of the arguments --evaluation --directory is required')
    if evaluation is not None and directory is not None:
        ctx.fail('argument --directory: not allowed with argument --evaluation')
    if regex and (files or index_dir is not None):
        ctx.fail('ranked options are incompatible with regex')
    if index_dir is not None and baseline:
        ctx.fail('measure distinct cache directories in separate runs')
    if evaluation:
        if queries:
            ctx.fail('provide either an evaluation or individual queries')
        fixture = load_fixture(evaluation)
        root, queries = fixture.local_root, search_bank(fixture, regex)
    else:
        root = directory or ''
    count = count or len(queries)
    if not 2 <= count <= len(queries):
        ctx.fail('expected at least two queries')
    queries = queries[:count]
    payload = [encode_jsonl([query]) for query in queries]
    base = [*(['regex'] if regex else []), '-d', root, '--json', *(['--files'] if files else [])]
    expected = [reference([binary, *base, '--', query]) for query in queries]
    if index_dir is not None:
        base.extend(['--index-dir', index_dir])
    commands = [[path, *base, '--batch'] for path in [*baseline, binary]]
    for argv in commands:
        session(argv, payload, expected)
    timings: list[list[list[float]]] = [[] for _ in commands]
    for turn in range(runs):
        order = [(i + turn // 2) % len(commands) for i in range(len(commands))]
        for i in alternate(order, turn):
            timings[i].append(session(commands[i], payload, expected))
    for argv, samples in zip(commands, timings, strict=True):
        subsequent = sorted(ms for sample in samples for ms in sample[1:])
        emit(
            {
                'command': argv,
                'requests': count,
                'samples_ms': samples,
                'input_hash': sha256(b''.join(payload)),
                'responses': [{'bytes': response.size, 'hits': response.hits} for response in expected],
                'first_ms': statistics.median(sample[0] for sample in samples),
                'subsequent_ms': statistics.median(subsequent),
                'p95_ms': subsequent[(95 * len(subsequent) - 1) // 100],
            }
        )


app = command(main, __doc__)

if __name__ == '__main__':
    app()
