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


def measure(binaries, source, query, runs, directory):
    indices = [directory / str(i) / 'ranked.rr' for i in range(len(binaries))]
    lookup = ['--json', '-d', str(source), '--', query]
    commands = [[binary, '--index-dir', str(index.parent), *lookup]
                for binary, index in zip(binaries, indices)]
    expected = subprocess.check_output([binaries[0], *lookup])
    for rebuild in (True, False):
        stage = [[*cmd[:1], '--reindex', *cmd[1:]] for cmd in commands] if rebuild else commands
        before = [] if rebuild else [fingerprint(path) for path in indices]
        for command in stage:
            if subprocess.check_output(command) != expected:
                raise ValueError(f'{command[0]} changed ranked output')
        results = interleave(stage, runs)
        if not rebuild and before != [fingerprint(path) for path in indices]:
            raise ValueError('warm queries rewrote a snapshot')
        for binary, path, samples in zip(binaries, indices, results):
            yield dict(binary=binary, directory=str(source), query=query,
                       mode='rebuild' if rebuild else 'warm', disk_bytes=path.stat().st_size,
                       output_sha256=hashlib.sha256(expected).hexdigest(), **samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary')
    parser.add_argument('directory', type=Path)
    parser.add_argument('query')
    parser.add_argument('--baseline')
    parser.add_argument('--runs', type=int, default=7)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('expected a positive run count')
    binaries = [binary for binary in (args.baseline, args.binary) if binary]
    with tempfile.TemporaryDirectory(dir='target') as scratch:
        if Path(scratch).resolve().is_relative_to(args.directory.resolve()):
            parser.error('use a source directory outside the scratch cache')
        for row in measure(binaries, args.directory, args.query, args.runs, Path(scratch)):
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
