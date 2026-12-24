#!/usr/bin/env python3
"""Compare fresh CLI searches, giving every repository one vote."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys

from measure import interleave
from report import load, validate
from swebench import CORPUS_POLICY, digest, isolated_environment, task_dir


def representatives(rows):
    """Use the upper median tree by size, with a fixed tie break independent of rankings."""
    groups = defaultdict(list)
    for row in rows:
        groups[row['repo']].append(row)
    for repo in sorted(groups):
        group = sorted(groups[repo], key=lambda row: (row['bytes'], row['id']))
        yield group[len(group) // 2]


def ratios(samples):
    if not samples or len({s['repo'] for s in samples}) != len(samples):
        raise ValueError('expected one sample group per repository')
    result = {}
    for key in ('ms', 'cpu_ms', 'rss_mib'):
        values = {s['repo']: s['candidate']['median'][key] / s['baseline']['median'][key]
                  for s in samples}
        worst = max(values, key=values.get)
        result[key] = dict(candidate_over_baseline=statistics.geometric_mean(values.values()),
                           faster_or_smaller=sum(v < 1 for v in values.values()),
                           worst_repo=worst, worst_ratio=values[worst])
    return result


def measure(row, args, reverse):
    if (not re.fullmatch('[0-9a-f]{40}', row['base'])
            or not re.fullmatch('[a-zA-Z0-9_.-]+', row['id'])
            or row.get('corpus_policy') != CORPUS_POLICY):
        raise ValueError('expected a direct run on an isolated corpus')
    dest = task_dir(args.cache, row)
    source = json.loads((dest / (row['id'] + '.json')).read_bytes())
    if (digest(json.dumps(source['queries'], sort_keys=True)) != row['query_hash']
            or any(row[key] != source[key] for key in ('files', 'bytes'))):
        raise ValueError('corpus or query mismatch')
    env = isolated_environment(dest)
    commands = [[str(b), '-d', str(dest / 'tree'), '--', source['queries'][args.query]]
                for b in (args.baseline, args.binary)]
    # Warm up both executables, check output outside the timed section.
    outputs = [subprocess.check_output(command, env=env) for command in commands]
    if not args.allow_output_change and outputs[0] != outputs[1]:
        raise ValueError(f"search output changed for {row['id']}")
    order = -1 if reverse else 1
    stats = interleave(commands[::order], args.runs, env=env)[::order]
    for data, output in zip(stats, outputs):
        data['output_sha256'] = hashlib.sha256(output).hexdigest()
    return {**{k: row[k] for k in ('repo', 'id', 'base', 'files', 'bytes', 'query_hash')},
            'baseline': stats[0], 'candidate': stats[1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks', type=Path, help='direct run JSONL with persistent prepared trees')
    parser.add_argument('--cache', type=Path, default=Path('target/swe'))
    parser.add_argument('--binary', type=Path, default=Path('target/release/rr'))
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--runs', type=int, default=7)
    parser.add_argument('--query', choices=['issue', 'literals', 'title'], default='issue')
    parser.add_argument('--allow-output-change', action='store_true',
                        help='compare versions with intentionally different rankers or formats')
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('expected a positive run count')
    rows = load(args.tasks)
    validate(rows)
    samples = []
    for i, row in enumerate(representatives(rows.values())):
        sample = measure(row, args, i % 2)
        samples.append(sample)
        print(row['repo'], *(round(sample[b]['median']['ms'], 2) for b in ('baseline', 'candidate')),
              file=sys.stderr, flush=True)
    print(json.dumps(dict(baseline=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
                          candidate=hashlib.sha256(args.binary.read_bytes()).hexdigest(),
                          query=args.query, repositories=len(samples), ratios=ratios(samples),
                          samples=samples)))


if __name__ == '__main__':
    main()
