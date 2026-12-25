"""Measure complete first and subsequent responses over real CLI pipes."""

import argparse
import json
import statistics
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from benchmarks.common.cli import BINARY, add_runs, positive
from benchmarks.common.data import encode_jsonl, parse_json, sha256
from benchmarks.common.process import Command, alternate, check_search
from benchmarks.generated.fixture import load_fixture, search_bank


class Response(NamedTuple):
    digest: str
    size: int
    hits: int


class Args(argparse.Namespace):
    binary: str
    baseline: list[str]
    runs: int
    regex: bool
    files: bool
    index_dir: str | None
    count: int | None
    evaluation: Path | None
    directory: str | None
    queries: list[str]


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', default=str(BINARY))
    parser.add_argument('--baseline', action='append', default=[])
    add_runs(parser)
    parser.add_argument('--regex', action='store_true')
    parser.add_argument('--files', action='store_true')
    parser.add_argument('--index-dir')
    parser.add_argument('--count', type=positive)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--evaluation', type=Path)
    source.add_argument('--directory')
    parser.add_argument('queries', nargs='*')
    args = parser.parse_args(namespace=Args())
    if args.regex and (args.files or args.index_dir is not None):
        parser.error('ranked options are incompatible with regex')
    if args.index_dir is not None and args.baseline:
        parser.error('measure distinct cache directories in separate runs')
    if args.evaluation:
        if args.queries:
            parser.error('provide either an evaluation or individual queries')
        fixture = load_fixture(args.evaluation)
        root, queries = fixture['local_root'], search_bank(fixture, args.regex)
    else:
        root, queries = args.directory or '', args.queries
    count = args.count or len(queries)
    if not 2 <= count <= len(queries):
        parser.error('expected at least two queries')
    queries = queries[:count]
    payload = [encode_jsonl([query]) for query in queries]
    base = [*(['regex'] if args.regex else []), '-d', root, '--json', *(['--files'] if args.files else [])]
    expected = [reference([args.binary, *base, '--', query]) for query in queries]
    if args.index_dir is not None:
        base.extend(['--index-dir', args.index_dir])
    commands = [[binary, *base, '--batch'] for binary in [*args.baseline, args.binary]]
    for command in commands:
        session(command, payload, expected)
    timings: list[list[list[float]]] = [[] for _ in commands]
    for turn in range(args.runs):
        order = [(i + turn // 2) % len(commands) for i in range(len(commands))]
        for i in alternate(order, turn):
            timings[i].append(session(commands[i], payload, expected))
    for command, samples in zip(commands, timings, strict=True):
        subsequent = sorted(ms for sample in samples for ms in sample[1:])
        print(
            json.dumps(
                {
                    'command': command,
                    'requests': count,
                    'samples_ms': samples,
                    'input_hash': sha256(b''.join(payload)),
                    'responses': [{'bytes': response.size, 'hits': response.hits} for response in expected],
                    'first_ms': statistics.median(sample[0] for sample in samples),
                    'subsequent_ms': statistics.median(subsequent),
                    'p95_ms': subsequent[(95 * len(subsequent) - 1) // 100],
                }
            )
        )


if __name__ == '__main__':
    main()
