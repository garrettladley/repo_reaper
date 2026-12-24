"""Compare independent CLI invocations with a streamed batch over the same checkout."""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

from measure import interleave, run


def patterns(examples):
    """Vary pattern shape using public identifier queries. No relevance labels are read."""
    result = []
    for item in examples:
        if item['query_shape'] != 'identifier':
            continue
        match = re.fullmatch(r'where is ([a-z0-9_]+) defined', item['query'])
        if not match:
            raise ValueError('expected generated identifier queries')
        name = match[1]
        verb, tail = name.split('_', 1)
        result.append([name, rf'\b{name}\b', rf'(?:{verb}|missing)_{tail}',
                       rf'{verb}_[a-z]+_{tail.split("_", 1)[1]}'][len(result) % 4])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary')
    parser.add_argument('evaluation', type=Path)
    parser.add_argument('--count', type=int, default=16)
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--index-dir')
    parser.add_argument('--files', action='store_true')
    parser.add_argument('--regex', action='store_true')
    parser.add_argument('--baseline', help='time two batch implementations against one scan reference')
    args = parser.parse_args()
    data = json.loads(args.evaluation.read_bytes())
    if args.regex and (args.index_dir or args.files):
        parser.error('--index-dir and --files are ranked options')
    available = patterns(data['examples']) if args.regex else [r['query'] for r in data['examples']]
    if not 0 < args.count <= len(available) or args.runs < 1:
        parser.error('expected a positive run count and enough queries')
    queries = available[:args.count]
    base = [args.binary, *(['regex'] if args.regex else []), '--json', '-d', data['local_root']]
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
    commands = [[args.baseline, *batch[1:]], batch] if args.baseline else [batch]
    for command in commands:
        if subprocess.check_output(command, input=payload) != expected:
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
        for command in commands:
            source.seek(0)
            if subprocess.check_output(command, stdin=source) != expected:
                raise ValueError('redirected batch differed from independent searches')
        if args.baseline:
            for command, measures in zip(commands, interleave(commands, args.runs, fd)):
                print(json.dumps(dict(mode='batch', queries=args.count, command=command, **measures)))
            return
        for i in range(args.runs):
            for label in list(samples)[::1 if i % 2 == 0 else -1]:
                samples[label].append(singles() if label == 'individual' else stream())
    for label, rows in samples.items():
        medians = {key: statistics.median(r[key] for r in rows) for key in rows[0]}
        print(json.dumps(dict(mode=label, queries=args.count, command=base,
                              median=medians, samples=rows)))


if __name__ == '__main__':
    main()
