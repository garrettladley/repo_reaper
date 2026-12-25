"""Generate small stress inputs for the command timer in a new directory."""

from pathlib import Path
from typing import Annotated, Literal, assert_never

import typer

from benchmarks.common.cli import command, emit

Workload = Literal['binaries', 'sparse-hits']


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
            emit({'type': 'match', 'data': data}, file=events)


def main(
    ctx: typer.Context,
    workload: Annotated[Workload, typer.Argument()],
    directory: Annotated[Path, typer.Argument()],
    implicit_offsets: Annotated[
        bool, typer.Option('--implicit-offsets', help='omit byte offsets from the sparse hits')
    ] = False,
) -> None:
    if implicit_offsets and workload != 'sparse-hits':
        ctx.fail('--implicit-offsets requires sparse-hits')
    directory.mkdir(parents=True)
    match workload:
        case 'binaries':
            binaries(directory)
        case 'sparse-hits':
            sparse_hits(directory, implicit_offsets)
        case _:
            assert_never(workload)


app = command(main, __doc__)

if __name__ == '__main__':
    app()
