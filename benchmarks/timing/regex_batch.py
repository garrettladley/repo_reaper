"""Time regex batches on a mixed fixture, including launch, output and exit."""

import hashlib
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Annotated

import typer

from benchmarks.common.cli import BINARY, Binary, Runs, command, emit
from benchmarks.common.data import Record, encode_jsonl, parse_json, sha256
from benchmarks.common.process import Command, Measurement, interleave
from benchmarks.generated.fixture import Example, load_fixture


class Output(Record):
    output_hash: str
    hits: int
    nonempty: int


class BatchRow(Output, Measurement):
    binary: str
    queries: int
    input_hash: str


def pattern(row: Example) -> str:
    """Search the selected fragment verbatim, including regex punctuation."""
    text = row.query
    match row.query_shape:
        case 'navigational':
            if len(text) < 2 or text[0] != '"' or text[-1] != '"':
                raise ValueError('expected a quoted navigational fragment')
            text = text[1:-1]
        case 'identifier':
            pass
        case _:
            raise ValueError('expected a mixed source query')
    if not text:
        raise ValueError('empty probe')
    return ''.join(('\\' if c in r'\.+*?()|[]{}^$' else '') + c for c in text)


def payload(examples: Sequence[Example], count: int) -> bytes:
    if not 1 <= count <= len(examples):
        raise ValueError('count must fit the fixture')
    return encode_jsonl(pattern(row) for row in examples[:count])


def warmup(argv: Command, source: IO[bytes], count: int) -> Output:
    digest = hashlib.sha256()
    rows = hits = nonempty = 0
    source.seek(0)
    with subprocess.Popen(argv, stdin=source, stdout=subprocess.PIPE) as proc:
        assert proc.stdout
        for line in proc.stdout:
            values = parse_json(list[object], line)
            digest.update(line)
            rows += 1
            nonempty += bool(values)
            hits += len(values)
        if proc.wait() or rows != count:
            raise RuntimeError(f'incomplete batch from {argv[0]}')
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
        for argv in commands[1:]:
            if warmup(argv, source, count) != reference:
                raise ValueError(f'changed regex output from {argv[0]}')
        samples = interleave(commands, runs, source.fileno(), first_byte=True)
    return [
        BatchRow(binary=argv[0], queries=count, input_hash=sha256(queries), **reference.dump(), **result.dump())
        for argv, result in zip(commands, samples, strict=True)
    ]


def main(
    ctx: typer.Context,
    fixture: Annotated[Path, typer.Argument(help='mixed eval.json with a local_root')],
    binary: Binary = BINARY,
    baseline: Annotated[Path | None, typer.Option()] = None,
    runs: Runs = 5,
    count: Annotated[int | None, typer.Option(min=1, help='take the first N probes in fixture order')] = None,
    patterns: Annotated[Path | None, typer.Option(help='alternate JSONL bank of regex strings')] = None,
) -> None:
    if count is not None and patterns is not None:
        ctx.fail('argument --patterns: not allowed with argument --count')
    loaded = load_fixture(fixture)
    root = Path(loaded.local_root)
    if not root.is_dir():
        ctx.fail('fixture root does not exist')
    examples = loaded.examples
    queries = patterns.read_bytes() if patterns else payload(examples, count or len(examples))
    for row in benchmark(root, queries, [path for path in (baseline, binary) if path], runs):
        emit(row)


app = command(main, __doc__)

if __name__ == '__main__':
    app()
