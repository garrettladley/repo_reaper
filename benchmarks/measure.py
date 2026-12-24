#!/usr/bin/env python3
"""Time independent processes, including startup and teardown. No extra packages."""
import argparse
import json
import os
import statistics
import sys
import time

def run(command, input_fd=None):
    actions = [(os.POSIX_SPAWN_OPEN, 1, os.devnull, os.O_WRONLY, 0)]
    if input_fd is not None:
        actions.append((os.POSIX_SPAWN_DUP2, input_fd, 0))
    start = time.perf_counter_ns()
    pid = os.posix_spawnp(command[0], command, os.environ, file_actions=actions)
    _, status, usage = os.wait4(pid, 0)
    elapsed_ms = (time.perf_counter_ns() - start) / 1e6
    if status != 0:
        raise SystemExit(f"{command!r} failed with wait status {status}")
    rss = usage.ru_maxrss / (1024 * 1024 if sys.platform == 'darwin' else 1024)
    return {'ms': elapsed_ms, 'rss_mib': rss, 'cpu_ms': (usage.ru_utime + usage.ru_stime) * 1000}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=7)
    parser.add_argument('--baseline', help='interleave this binary using the same arguments')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command or args.runs < 1:
        parser.error('expected a command and a positive run count')
    commands = [args.command]
    if args.baseline:
        commands.insert(0, [args.baseline, *args.command[1:]])
    results = [[] for _ in commands]
    for command in commands:
        run(command)
    for i in range(args.runs):
        for j in range(len(commands))[::1 if i % 2 == 0 else -1]:
            results[j].append(run(commands[j]))
    for command, samples in zip(commands, results):
        print(json.dumps({'command': command, 'samples': samples,
                          'median': {key: statistics.median(r[key] for r in samples)
                                     for key in samples[0]}}))

if __name__ == '__main__':
    main()
