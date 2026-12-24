"""Measure complete first and subsequent responses over real CLI pipes."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time

from repeat import patterns


def reference(command):
    proc = subprocess.run(command, stdout=subprocess.PIPE)
    if proc.returncode not in (0, 1):
        raise RuntimeError(f'single query failed with status {proc.returncode}')
    if not proc.stdout.endswith(b'\n') or proc.stdout.count(b'\n') != 1:
        raise ValueError('expected a single JSON response')
    hits = json.loads(proc.stdout)
    if not isinstance(hits, list) or bool(hits) != (proc.returncode == 0):
        raise ValueError('inconsistent response status')
    return hashlib.sha256(proc.stdout).digest(), len(proc.stdout), len(hits)


def session(command, payload, expected):
    # Send one request at a time. Include process launch in first-response
    # latency and stop the clock at the last byte of each complete response.
    intervals = []
    start = time.perf_counter_ns()
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            for index, (record, (digest, size, _)) in enumerate(zip(payload, expected)):
                if index:
                    start = time.perf_counter_ns()
                proc.stdin.write(record)
                proc.stdin.flush()
                data = proc.stdout.readline(size + 1)
                intervals.append((time.perf_counter_ns() - start) / 1e6)
                if len(data) != size or hashlib.sha256(data).digest() != digest:
                    raise ValueError(f'response {index + 1} differs from the direct search')
            proc.stdin.close()
            if proc.stdout.read(1) or proc.wait(timeout=60):
                raise ValueError('trailing output or nonzero batch exit')
        finally:
            if proc.poll() is None:
                proc.kill()
    return intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', default='target/release/rr')
    parser.add_argument('--baseline', action='append', default=[])
    parser.add_argument('--runs', type=int, default=7)
    parser.add_argument('--regex', action='store_true')
    parser.add_argument('--files', action='store_true')
    parser.add_argument('--index-dir')
    parser.add_argument('--count', type=int)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--evaluation', type=Path)
    source.add_argument('--directory')
    parser.add_argument('queries', nargs='*')
    args = parser.parse_args()
    if args.regex and (args.files or args.index_dir):
        parser.error('ranked options are incompatible with regex')
    if args.evaluation:
        if args.queries:
            parser.error('provide either an evaluation or individual queries')
        data = json.loads(args.evaluation.read_bytes())
        root = data['local_root']
        queries = patterns(data['examples']) if args.regex else [r['query'] for r in data['examples']]
    else:
        root, queries = args.directory, args.queries
    count = len(queries) if args.count is None else args.count
    if args.runs < 1 or not 2 <= count <= len(queries):
        parser.error('expected at least two queries and a positive run count')
    queries = queries[:count]
    payload = [(json.dumps(q) + '\n').encode() for q in queries]
    base = [*(['regex'] if args.regex else []), '-d', root, '--json']
    if args.files:
        base.append('--files')
    expected = [reference([args.binary, *base, '--', q]) for q in queries]
    if args.index_dir:
        if args.baseline:
            parser.error('measure distinct cache directories in separate runs')
        base.extend(['--index-dir', args.index_dir])
    commands = [[binary, *base, '--batch'] for binary in [*args.baseline, args.binary]]
    for command in commands:
        session(command, payload, expected)
    timings = [[] for _ in commands]
    for turn in range(args.runs):
        order = [(j + turn // 2) % len(commands) for j in range(len(commands))]
        for idx in order[::1 if turn % 2 == 0 else -1]:
            timings[idx].append(session(commands[idx], payload, expected))
    for cmd, samples in zip(commands, timings):
        subsequent = sorted(t for sample in samples for t in sample[1:])
        print(json.dumps(dict(command=cmd, requests=count, samples_ms=samples,
                              input_hash=hashlib.sha256(b''.join(payload)).hexdigest(),
                              responses=[dict(bytes=size, hits=n) for _, size, n in expected],
                              first_ms=statistics.median(s[0] for s in samples),
                              subsequent_ms=statistics.median(subsequent),
                              p95_ms=subsequent[(95 * len(subsequent) - 1) // 100])))


if __name__ == '__main__':
    main()
