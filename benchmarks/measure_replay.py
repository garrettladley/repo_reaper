"""Replay one ripgrep stream per issue through both versions of the ranked CLI."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import agent
import measure
from swebench import cases, digest, task_dir


def benchmark(cache, task, binaries, runs, transport='lines'):
    root = task_dir(cache, task) / 'tree'
    issue = task['issue']
    # Use one selector for both binaries. Neither command receives patch data.
    words = agent.suggest(binaries[-1], issue, 90)
    option = '--paths0' if transport == 'paths' else '--stdin'
    commands = [[str(binary), option, '--json', '--lines', '21', '-n10', '--', issue]
                for binary in binaries]
    with tempfile.TemporaryFile(dir=cache) as stream:
        if transport == 'paths':
            paths, _ = agent.path_stream(root, words, stream, 90)
        else:
            paths, _, _ = agent.replay(root, words, stream, 90)
        if not paths:
            raise ValueError(f"empty candidate pool for {task['id']}")
        fd = stream.fileno()
        previous = Path.cwd()
        try:
            # ripgrep emits paths relative to its own working directory.
            os.chdir(root)
            outputs = []
            for command in commands:
                os.lseek(fd, 0, os.SEEK_SET)
                outputs.append(subprocess.check_output(command, stdin=fd, timeout=90))
            if any(output != outputs[0] for output in outputs):
                raise ValueError(f"rerankers disagree for {task['id']}")
            measurements = measure.interleave(commands, runs, fd)
        finally:
            os.chdir(previous)
        return [dict(id=task['id'], transport=transport, binary=str(path), bytes=os.fstat(fd).st_size,
                     candidates=len(paths), input_hash=digest(json.dumps([issue, words])),
                     **summary) for path, summary in zip(binaries, measurements)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=Path('target/release/rr'))
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--cache', type=Path, default=Path('target/swe'))
    parser.add_argument('--runs', type=int, default=7)
    parser.add_argument('--transport', choices=['lines', 'paths'], default='lines')
    parser.add_argument('ids', nargs='+')
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('expected a positive run count')
    binaries = [path.resolve() for path in (args.baseline, args.binary) if path]
    tasks = {task['id']: task for task in cases(args.cache)}
    for ident in args.ids:
        if ident not in tasks:
            parser.error(f'unknown instance {ident}')
        for row in benchmark(args.cache, tasks[ident], binaries, args.runs, args.transport):
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
