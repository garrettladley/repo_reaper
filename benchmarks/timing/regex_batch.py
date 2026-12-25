"""Time regex batches on a mixed fixture, including launch, output and exit."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import IO, TypedDict

from benchmarks.common.cli import BINARY, add_runs, positive
from benchmarks.common.data import encode_jsonl, parse_json, sha256
from benchmarks.common.process import Command, Measurement, interleave
from benchmarks.generated.fixture import Example, load_fixture


class Output(TypedDict):
    output_hash: str
    hits: int
    nonempty: int


class BatchRow(Output, Measurement):
    binary: str
    queries: int
    input_hash: str


class Args(argparse.Namespace):
    fixture: Path
    binary: Path
    baseline: Path | None
    runs: int
    count: int | None
    patterns: Path | None


def pattern(row: Example) -> str:
    """Search the selected fragment verbatim, including regex punctuation."""
    text = row['query']
    if row['query_shape'] == 'navigational':
        if len(text) < 2 or text[0] != '"' or text[-1] != '"':
            raise ValueError('expected a quoted navigational fragment')
        text = text[1:-1]
    elif row['query_shape'] != 'identifier':
        raise ValueError('expected a mixed source query')
    if not text:
        raise ValueError('empty probe')
    return ''.join(('\\' if c in r'\.+*?()|[]{}^$' else '') + c for c in text)


def payload(examples: Sequence[Example], count: int) -> bytes:
    if not 1 <= count <= len(examples):
        raise ValueError('count must fit the fixture')
    return encode_jsonl(pattern(row) for row in examples[:count])


def warmup(command: Command, source: IO[bytes], count: int) -> Output:
    digest = hashlib.sha256()
    rows = hits = nonempty = 0
    source.seek(0)
    with subprocess.Popen(command, stdin=source, stdout=subprocess.PIPE) as proc:
        assert proc.stdout
        for line in proc.stdout:
            values = parse_json(list[object], line)
            digest.update(line)
            rows += 1
            nonempty += bool(values)
            hits += len(values)
        if proc.wait() or rows != count:
            raise RuntimeError(f'incomplete batch from {command[0]}')
    return Output(output_hash=digest.hexdigest(), hits=hits, nonempty=nonempty)


def benchmark(root: Path, queries: bytes, binaries: Sequence[Path], runs: int) -> list[BatchRow]:
    count = queries.count(b'\n')
    if count == 0 or not queries.endswith(b'\n'):
        raise ValueError('expected newline-terminated queries')
    commands = [
        [str(binary), '--respect-gitignore', 'false', 'regex', '-d', str(root), '--json', '--batch']
        for binary in binaries
    ]
    with tempfile.TemporaryFile() as source:
        source.write(queries)
        reference = warmup(commands[0], source, count)
        for command in commands[1:]:
            if warmup(command, source, count) != reference:
                raise ValueError(f'changed regex output from {command[0]}')
        samples = interleave(commands, runs, source.fileno(), first_byte=True)
    return [
        BatchRow(binary=command[0], queries=count, input_hash=sha256(queries), **reference, **result)
        for command, result in zip(commands, samples, strict=True)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixture', type=Path, help='mixed eval.json with a local_root')
    parser.add_argument('--binary', type=Path, default=BINARY)
    parser.add_argument('--baseline', type=Path)
    add_runs(parser, 5)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--count', type=positive, help='take the first N probes in fixture order')
    group.add_argument('--patterns', type=Path, help='alternate JSONL bank of regex strings')
    args = parser.parse_args(namespace=Args())
    fixture = load_fixture(args.fixture)
    root = Path(fixture['local_root'])
    if not root.is_dir():
        parser.error('fixture root does not exist')
    examples = fixture['examples']
    queries = args.patterns.read_bytes() if args.patterns else payload(examples, args.count or len(examples))
    for row in benchmark(root, queries, [path for path in (args.baseline, args.binary) if path], args.runs):
        print(json.dumps(row))


if __name__ == '__main__':
    main()
