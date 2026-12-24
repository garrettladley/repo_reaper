"""Measure ordered regex output under dense matches and large inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from measure import interleave


def warmup(command):
    digest = hashlib.sha256()
    count = 0
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        for chunk in iter(lambda: proc.stdout.read(1 << 18), b''):
            count += chunk.count(b'\n')
            digest.update(chunk)
        if proc.wait() != 0:
            raise RuntimeError(f'{command[0]} failed during regex warm-up')
    return count, digest.digest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', default='target/release/rr')
    parser.add_argument('--baseline')
    parser.add_argument('--runs', type=int, default=7)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('expected a positive run count')
    for name, pattern, files, content, expected in [
        ('dense', '.', 48, b'abc\n' * 8192, 48 * 3 * 8192),
        ('large', 'needle', 32, b'needle\n' + b'0123456789abcdef' * 65536, 32),
    ]:
        with tempfile.TemporaryDirectory(dir='target') as directory:
            for index in range(files):
                (Path(directory) / f'{index:02}.txt').write_bytes(content)
            commands = [[binary, '-d', directory, 'regex', pattern]
                        for binary in [args.baseline, args.binary] if binary]
            responses = [warmup(command) for command in commands]
            if responses[0][0] != expected or len(set(responses)) != 1:
                raise ValueError(f'unexpected result count or changed output on {name} corpus')
            for command, measures in zip(commands, interleave(commands, args.runs)):
                print(json.dumps(dict(workload=name, binary=command[0], files=files,
                                      bytes=files * len(content), matches=expected, **measures)))


if __name__ == '__main__':
    main()
