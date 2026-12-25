"""Generate small stress inputs for the command timer in a new directory."""

import argparse
import json
from pathlib import Path
from typing import Literal


class Args(argparse.Namespace):
    workload: Literal['binaries', 'sparse-hits']
    directory: Path
    implicit_offsets: bool


def binaries(root: Path) -> None:
    """Write one matching text file beside four sparse 64 MiB binaries."""
    (root / 'visible.txt').write_text('reschedule_service_process')
    for i in range(4):
        with (root / f'archive{i}').open('wb') as out:
            out.write(b'B' * (4100 if i == 0 else 20))
            out.truncate(64 << 20)


def sparse_hits(root: Path, implicit_offsets: bool) -> None:
    """Place one hit after 4,194,304 short lines in each file, with a matching ripgrep stream."""
    tree = root / 'tree'
    tree.mkdir()
    with (root / 'events').open('w') as events:
        for i in range(12):
            path = tree / f'file{i}.txt'
            with path.open('wb') as out:
                for _ in range(8):
                    out.write(b'q\n' * (1 << 19))
                out.write(b'parse_network_packet\ntrailer\n')
            data: dict[str, object] = {
                'path': {'text': str(path)},
                'line_number': (1 << 22) + 1,
                'lines': {'text': 'parse_network_packet\n'},
            }
            if not implicit_offsets:
                data['absolute_offset'] = 1 << 23
            print(json.dumps({'type': 'match', 'data': data}), file=events)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workload', choices=['binaries', 'sparse-hits'])
    parser.add_argument('directory', type=Path)
    parser.add_argument('--implicit-offsets', action='store_true', help='omit byte offsets from the sparse hits')
    args = parser.parse_args(namespace=Args())
    if args.implicit_offsets and args.workload != 'sparse-hits':
        parser.error('--implicit-offsets requires sparse-hits')
    args.directory.mkdir(parents=True)
    if args.workload == 'binaries':
        binaries(args.directory)
    else:
        sparse_hits(args.directory, args.implicit_offsets)


if __name__ == '__main__':
    main()
