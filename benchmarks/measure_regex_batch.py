"""Time regex batches on a mixed fixture, including launch, output and exit."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from measure import interleave


def pattern(row):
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


def payload(examples, count):
    if not 1 <= count <= len(examples):
        raise ValueError('count must fit the fixture')
    return b''.join((json.dumps(pattern(row)) + '\n').encode() for row in examples[:count])


def warmup(command, source, count):
    digest = hashlib.sha256()
    rows = hits = nonempty = 0
    source.seek(0)
    with subprocess.Popen(command, stdin=source, stdout=subprocess.PIPE) as proc:
        for line in proc.stdout:
            values = json.loads(line)
            if not isinstance(values, list):
                raise ValueError('expected one JSON array per query')
            digest.update(line)
            rows += 1
            nonempty += bool(values)
            hits += len(values)
        if proc.wait() or rows != count:
            raise RuntimeError(f'incomplete batch from {command[0]}')
    return dict(output_hash=digest.hexdigest(), hits=hits, nonempty=nonempty)


def benchmark(root, queries, binaries, runs):
    count = queries.count(b'\n')
    if count == 0 or not queries.endswith(b'\n'):
        raise ValueError('expected newline-terminated queries')
    commands = [[str(binary), '--respect-gitignore', 'false', 'regex', '-d', str(root),
                 '--json', '--batch'] for binary in binaries]
    with tempfile.TemporaryFile() as source:
        source.write(queries)
        reference = warmup(commands[0], source, count)
        for command in commands[1:]:
            if warmup(command, source, count) != reference:
                raise ValueError(f'changed regex output from {command[0]}')
        samples = interleave(commands, runs, source.fileno(), first_byte=True)
    return [dict(binary=command[0], queries=count,
                 input_hash=hashlib.sha256(queries).hexdigest(), **reference, **result)
            for command, result in zip(commands, samples)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixture', type=Path, help='mixed eval.json with a local_root')
    parser.add_argument('--binary', type=Path, default=Path('target/release/rr'))
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--runs', type=int, default=5)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--count', type=int, help='take the first N probes in fixture order')
    group.add_argument('--patterns', type=Path, help='alternate JSONL bank of regex strings')
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('expected a positive run count')
    source = json.loads(args.fixture.read_bytes())
    root = Path(source['local_root'])
    if not root.is_dir():
        parser.error('fixture root does not exist')
    if args.patterns:
        queries = args.patterns.read_bytes()
    else:
        examples = source['examples']
        queries = payload(examples, len(examples) if args.count is None else args.count)
    binaries = [binary for binary in (args.baseline, args.binary) if binary]
    for result in benchmark(root, queries, binaries, args.runs):
        print(json.dumps(result))


if __name__ == '__main__':
    main()
