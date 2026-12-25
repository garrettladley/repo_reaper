"""Compare independent CLI invocations with a streamed batch over the same checkout."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

from benchmarks.common.cli import add_runs, positive
from benchmarks.common.data import encode_jsonl
from benchmarks.common.process import Command, Sample, alternate, interleave, measurement, run
from benchmarks.generated.fixture import load_fixture, search_bank


class Args(argparse.Namespace):
    binary: str
    evaluation: Path
    count: int
    runs: int
    index_dir: str | None
    files: bool
    regex: bool
    baseline: str | None


def series(commands: list[Command]) -> Sample:
    """Add up the time of consecutive processes and take their largest peak RSS."""
    rows = [run(command) for command in commands]
    return {key: (max if key == 'rss_mib' else sum)(row[key] for row in rows) for key in rows[0]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary')
    parser.add_argument('evaluation', type=Path)
    parser.add_argument('--count', type=positive, default=16)
    add_runs(parser, 5)
    parser.add_argument('--index-dir')
    parser.add_argument('--files', action='store_true')
    parser.add_argument('--regex', action='store_true')
    parser.add_argument('--baseline', help='time two batch implementations against one scan reference')
    args = parser.parse_args(namespace=Args())
    if args.regex and (args.index_dir is not None or args.files):
        parser.error('--index-dir and --files are ranked options')
    fixture = load_fixture(args.evaluation)
    available = search_bank(fixture, args.regex)
    if args.count > len(available):
        parser.error('expected enough queries')
    queries = available[: args.count]
    base = [
        args.binary,
        *(['regex'] if args.regex else []),
        '--json',
        '-d',
        fixture['local_root'],
        *(['--index-dir', args.index_dir] if args.index_dir is not None else []),
        *(['--files'] if args.files else []),
    ]
    individual = [[*base, '--', text] for text in queries]
    batch = [*base, '--batch']
    commands = [[args.baseline, *batch[1:]], batch] if args.baseline is not None else [batch]
    # Check identical output during the discarded warmup. The workload uses
    # declaration queries with nonempty answers, so every child must succeed.
    expected = b''.join(subprocess.check_output(command) for command in individual)
    with tempfile.TemporaryFile() as source:
        source.write(encode_jsonl(queries))
        fd = source.fileno()
        for command in commands:
            source.seek(0)
            if subprocess.check_output(command, stdin=source) != expected:
                raise ValueError('batch responses differed from independent searches')
        if args.baseline is not None:
            for command, measures in zip(commands, interleave(commands, args.runs, fd), strict=True):
                print(json.dumps(dict(mode='batch', queries=args.count, command=command, **measures)))
            return
        samples: dict[str, list[Sample]] = {'individual': [], 'batch': []}
        for turn in range(args.runs):
            for label in alternate(list(samples), turn):
                os.lseek(fd, 0, os.SEEK_SET)
                samples[label].append(series(individual) if label == 'individual' else run(batch, fd))
    for label, rows in samples.items():
        print(json.dumps(dict(mode=label, queries=args.count, command=base, **measurement(rows))))


if __name__ == '__main__':
    main()
