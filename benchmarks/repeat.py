"""Compare repeated ranked CLI invocations with one streamed batch over the same checkout."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

from measure import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary')
    parser.add_argument('evaluation', type=Path)
    parser.add_argument('--count', type=int, default=16)
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--index-dir')
    parser.add_argument('--files', action='store_true')
    args = parser.parse_args()
    data = json.loads(args.evaluation.read_bytes())
    if not 0 < args.count <= len(data['examples']) or args.runs < 1:
        parser.error('expected a positive run count and enough queries')
    queries = [r['query'] for r in data['examples'][:args.count]]
    base = [args.binary, '--json', '-d', data['local_root']]
    if args.index_dir:
        base.extend(['--index-dir', args.index_dir])
    if args.files:
        base.append('--files')
    individual = [[*base, '--', text] for text in queries]
    batch = [*base, '--batch']
    payload = ''.join(json.dumps(text) + '\n' for text in queries).encode()
    # Check identical output during the discarded warmup. The workload uses
    # declaration queries with nonempty answers, so every child must succeed.
    expected = b''.join(subprocess.check_output(cmd) for cmd in individual)
    if subprocess.check_output(batch, input=payload) != expected:
        raise ValueError('batch responses differed from independent searches')

    def singles():
        rows = [run(cmd) for cmd in individual]
        return {key: (max if key == 'rss_mib' else sum)(r[key] for r in rows)
                for key in rows[0]}

    def stream():
        os.lseek(fd, 0, os.SEEK_SET)
        return run(batch, fd)

    samples = {'individual': [], 'batch': []}
    with tempfile.TemporaryFile() as source:
        source.write(payload)
        source.flush()
        fd = source.fileno()
        for i in range(args.runs):
            for label in list(samples)[::1 if i % 2 == 0 else -1]:
                samples[label].append(singles() if label == 'individual' else stream())
    for label, rows in samples.items():
        medians = {key: statistics.median(r[key] for r in rows) for key in rows[0]}
        print(json.dumps(dict(mode=label, queries=args.count, command=base,
                              median=medians, samples=rows)))


if __name__ == '__main__':
    main()
