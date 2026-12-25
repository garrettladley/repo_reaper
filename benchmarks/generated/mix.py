"""Select one isolated revision per project from a single repository split.

Pass direct run files stored beside their prepared trees. Give the output to `just bench mix`.
"""

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Annotated

import typer

from benchmarks.common.cli import command, emit
from benchmarks.common.data import Record
from benchmarks.issues.corpus import CORPUS_POLICY, task_dir
from benchmarks.issues.models import Split
from benchmarks.issues.runs import load, representatives, validate
from benchmarks.issues.sampling import split


class Source(Record):
    name: str
    root: str
    base: str
    files: int
    bytes: int


def sources(paths: Iterable[Path], partition: Split = 'dev') -> Iterator[Source]:
    groups = []
    trees = {}
    for path in paths:
        rows = load(path)
        validate(rows)
        for row in rows.values():
            if (
                row.split != partition
                or split(row.repo) != partition
                or row.mode != 'run'
                or row.corpus_policy != CORPUS_POLICY
                or row.checked_count is not True
            ):
                raise ValueError(f'expected verified file counts on a direct {partition} run')
            groups.append(row)
            trees[row.repo, row.id] = task_dir(path.parent, row) / 'tree'
    for row in representatives(groups):
        root = trees[row.repo, row.id]
        if not root.is_dir():
            raise ValueError(f'prepare the missing tree for {row.repo}')
        yield Source(name=row.repo, root=str(root.resolve()), base=row.base, files=row.files, bytes=row.bytes)


def main(
    runs: Annotated[list[Path], typer.Argument(help='balanced direct run JSONL files in their cache directories')],
    split: Annotated[Split, typer.Option(help='repository split of every run')] = 'dev',
) -> None:
    emit(list(sources(runs, split)), indent=2)


app = command(main, __doc__)

if __name__ == '__main__':
    app()
