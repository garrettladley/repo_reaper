"""Isolate excerpt retrieval after indexing. Require exact JSON equality and --frozen-index."""

import argparse
import json
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path

from benchmarks.common.cli import BINARY, add_runs
from benchmarks.common.data import parse_json
from benchmarks.common.process import interleave
from benchmarks.issues.agent import Excerpt
from benchmarks.issues.passages import validate


class Args(argparse.Namespace):
    binary: str
    baseline: list[str]
    runs: int


def workloads() -> Iterator[tuple[str, bytes, str]]:
    # Many short rows expose per-line storage. A dense file stresses repeated
    # terms and a source location bounds the part requiring lexical scoring.
    tail = b'needleMarker\r\n'
    sparse = b'\n' * (1 << 23) + tail + b'\n' * 256
    yield 'sparse', sparse, 'needleMarker'
    yield 'location', sparse, 'needleMarker input.code:8388609'
    dense = 'alpha needleMarker β\r\n'.encode() * (1 << 16)
    yield 'dense', dense, 'alpha needleMarker'
    # "input" occurs only in the filename. No excerpt can cover every term.
    yield 'partial', dense, 'alpha needleMarker input'
    yield 'late', dense + b'lateMarker\n', 'alpha needleMarker lateMarker'
    yield 'long', b'a ' * (1 << 19) + tail, 'needleMarker'


def measure(binaries: Sequence[str], runs: int, name: str, text: bytes, query: str) -> None:
    with tempfile.TemporaryDirectory(dir='target') as tmp:
        tree = Path(tmp) / 'src'
        tree.mkdir()
        (tree / 'input.code').write_bytes(text)
        commands = []
        expected = None
        for i, binary in enumerate(binaries):
            cmd = [binary, '-d', str(tree), '--index-dir', str(Path(tmp) / f'cache-{i}'), '--json', query]
            built = subprocess.check_output(cmd)
            cmd.append('--frozen-index')
            warm = subprocess.check_output(cmd)
            if built != warm or (expected is not None and expected != warm):
                raise ValueError(f'inconsistent output on {name}')
            expected = warm
            (hit,) = parse_json(list[Excerpt], warm)
            validate(text, hit, 21)
            if (
                text[hit['start_byte'] : hit['end_byte']].decode() != hit['content']
                or 'needleMarker' not in hit['content']
            ):
                raise ValueError(f'missing or incorrect evidence on {name}')
            commands.append(cmd)
        for command, result in zip(commands, interleave(commands, runs), strict=True):
            print(
                json.dumps(dict(workload=name, binary=command[0], bytes=len(text), lines=text.count(b'\n'), **result)),
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', default=str(BINARY))
    parser.add_argument('--baseline', action='append', default=[])
    add_runs(parser)
    args = parser.parse_args(namespace=Args())
    for name, text, query in workloads():
        measure([*args.baseline, args.binary], args.runs, name, text, query)


if __name__ == '__main__':
    main()
