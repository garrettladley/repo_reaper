"""Compare persistent index formats with a separate empty cache per binary."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from measure import interleave


def fingerprint(index):
    info = index.stat()
    return info.st_ino, info.st_mtime_ns, info.st_size


def measure(binaries, source, query, runs, directory, frozen=False):
    indices = [directory / str(i) / 'ranked.rr' for i in range(len(binaries))]
    lookup = ['--json', '-d', str(source), '--', query]
    commands = [[binary, '--index-dir', str(index.parent), *lookup]
                for binary, index in zip(binaries, indices)]
    expected = subprocess.check_output([binaries[0], *lookup])
    for rebuild in (True, False):
        stage = [[*cmd[:1], '--reindex', *cmd[1:]] for cmd in commands] if rebuild else commands
        modes = ['rebuild' if rebuild else 'warm'] * len(commands)
        if not rebuild and frozen:
            stage = [*commands, *[[cmd[0], '--frozen-index', *cmd[1:]] for cmd in commands]]
            modes += ['frozen'] * len(commands)
        before = [] if rebuild else [fingerprint(path) for path in indices]
        for command in stage:
            if subprocess.check_output(command) != expected:
                raise ValueError(f'{command[0]} changed ranked output')
        results = interleave(stage, runs)
        if not rebuild and before != [fingerprint(path) for path in indices]:
            raise ValueError('warm queries rewrote a snapshot')
        for i, command in enumerate(stage):
            path = indices[i % len(indices)]
            yield dict(binary=command[0], directory=str(source), query=query,
                       mode=modes[i], disk_bytes=path.stat().st_size,
                       output_sha256=hashlib.sha256(expected).hexdigest(), **results[i])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary')
    parser.add_argument('directory', type=Path)
    parser.add_argument('query')
    parser.add_argument('--baseline')
    parser.add_argument('--frozen', action='store_true',
                        help='interleave --frozen-index and validating reads of the same snapshot')
    parser.add_argument('--runs', type=int, default=7)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('expected a positive run count')
    binaries = [binary for binary in (args.baseline, args.binary) if binary]
    with tempfile.TemporaryDirectory(dir='target') as scratch:
        if Path(scratch).resolve().is_relative_to(args.directory.resolve()):
            parser.error('use a source directory outside the scratch cache')
        for row in measure(binaries, args.directory, args.query, args.runs, Path(scratch), args.frozen):
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
