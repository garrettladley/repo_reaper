#!/usr/bin/env python3
"""Time independent processes, including startup and teardown. No extra packages."""
import argparse
import json
import os
import statistics
import sys
import time


def run(command, input_fd=None, first_byte=False, *, env=None):
    if first_byte:
        read, write = os.pipe()
        with os.fdopen(read, 'rb') as reader, os.fdopen(write, 'wb') as writer:
            return _run(command, input_fd, reader, writer, env)
    return _run(command, input_fd, None, None, env)


def _run(command, input_fd, reader, writer, env):
    actions = ([(os.POSIX_SPAWN_DUP2, writer.fileno(), 1)] if writer is not None else
               [(os.POSIX_SPAWN_OPEN, 1, os.devnull, os.O_WRONLY, 0)])
    if input_fd is not None:
        actions.append((os.POSIX_SPAWN_DUP2, input_fd, 0))
    start = time.perf_counter_ns()
    pid = os.posix_spawnp(command[0], command, os.environ if env is None else env, file_actions=actions)
    first_ms = None
    if writer is not None:
        writer.close()
        if reader.read(1):
            first_ms = (time.perf_counter_ns() - start) / 1e6
        while reader.read(1 << 16):
            pass
    _, status, usage = os.wait4(pid, 0)
    elapsed_ms = (time.perf_counter_ns() - start) / 1e6
    if status != 0:
        raise SystemExit(f"{command[0]!r} failed with wait status {status}")
    rss = usage.ru_maxrss / (1024 * 1024 if sys.platform == 'darwin' else 1024)
    sample = {'ms': elapsed_ms, 'rss_mib': rss, 'cpu_ms': (usage.ru_utime + usage.ru_stime) * 1000}
    if writer is not None:
        if first_ms is None:
            raise ValueError('no stdout for first-byte timing')
        sample['first_ms'] = first_ms
    return sample


def interleave(commands, runs, input_fd=None, first_byte=False, *, env=None):
    """Collect independent process samples after the caller's discarded warm-up."""
    if runs < 1:
        raise ValueError('expected a positive run count')
    results = [[] for _ in commands]
    for i in range(runs):
        for j in range(len(commands))[::1 if i % 2 == 0 else -1]:
            if input_fd is not None:
                os.lseek(input_fd, 0, os.SEEK_SET)
            results[j].append(run(commands[j], input_fd, first_byte, env=env))
    return [dict(samples=rows, median={key: statistics.median(row[key] for row in rows)
                                       for key in rows[0]}) for rows in results]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=7)
    parser.add_argument('--baseline', help='interleave this binary using the same arguments')
    parser.add_argument('--input', help='rewind this file before each process reads stdin')
    parser.add_argument('--first-byte', action='store_true', help='time first stdout byte via a pipe')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command or args.runs < 1:
        parser.error('expected a command and a positive run count')
    commands = [args.command]
    if args.baseline:
        commands.insert(0, [args.baseline, *args.command[1:]])

    def samples(fd=None):
        interleave(commands, 1, fd, args.first_byte)
        return interleave(commands, args.runs, fd, args.first_byte)

    if args.input:
        with open(args.input, 'rb') as stream:
            results = samples(stream.fileno())
    else:
        results = samples()
    for command, measures in zip(commands, results):
        print(json.dumps(dict(command=command, **measures)))

if __name__ == '__main__':
    main()
