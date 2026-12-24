"""Measure the first fresh lookup after each small edit on a private generated tree."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

from measure import run


def update(paths, version):
    # Each step changes the bytes even when a file toggles back to the same term.
    term = 'newneedle' if version % 2 else 'oldneedle'
    for path in paths:
        prior = path.stat() if path.exists() else None
        path.write_text(f'{term} version{version:08d}\n', encoding='ascii')
        if prior is not None:
            os.utime(path, ns=(prior.st_atime_ns, prior.st_mtime_ns))


def collect(args, directory):
    fixture = directory / 'fixture'
    subprocess.run([args.generator, str(fixture), args.scale, str(args.seed)],
                   stdout=subprocess.DEVNULL, check=True)
    tree = fixture / 'tree'
    paths = [tree / f'edited{i:04d}.src' for i in range(args.edits)]
    (tree / 'fixed.src').write_bytes(b'oldneedle\n')
    update(paths, 0)
    lookup = ['--json', '-d', str(tree), 'oldneedle']
    commands = [[binary, '--index-dir', str(directory / f'index{i}'), *lookup]
                for i, binary in enumerate(filter(None, (args.baseline, args.binary)))]
    samples = [[] for _ in commands]
    for command in commands:
        run(command)
    # Exercise both appearance and disappearance. Time the following edits only.
    for step in (1, 2):
        update(paths, step)
        expected = subprocess.check_output([args.binary, *lookup])
        if len(json.loads(expected)) != (1 if step == 1 else min(10, args.edits + 1)):
            raise ValueError('unexpected reference matches')
        for command in commands:
            if subprocess.check_output(command) != expected:
                raise ValueError(f'{command[0]} disagrees with a fresh search at step {step}')
    for i in range(args.runs):
        update(paths, i + 3)
        for j in range(len(commands))[::1 if i % 2 == 0 else -1]:
            samples[j].append(run(commands[j]))
    for i, (command, rows) in enumerate(zip(commands, samples)):
        median = {k: statistics.median(row[k] for row in rows) for k in rows[0]}
        size = sum(p.stat().st_size for p in (directory / f'index{i}').rglob('*') if p.is_file())
        print(json.dumps(dict(binary=command[0], scale=args.scale, seed=args.seed, edits=args.edits,
                              samples=rows, median=median, cache_bytes=size)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', default='target/release/rr')
    parser.add_argument('--baseline')
    parser.add_argument('--generator', default='target/release/repo-reaper-workload')
    parser.add_argument('--scale', choices=('micro', 'small', 'medium', 'large', 'xl'), default='medium')
    parser.add_argument('--seed', type=int, default=1592642302)
    parser.add_argument('--runs', type=int, default=7)
    parser.add_argument('--edits', type=int, default=1)
    args = parser.parse_args()
    if args.runs < 1 or args.edits < 1:
        parser.error('runs and edits must be positive')
    with tempfile.TemporaryDirectory(dir='target') as temp:
        collect(args, Path(temp))


if __name__ == '__main__':
    main()
