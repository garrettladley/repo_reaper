"""Select one isolated revision per project from a single repository split.

Pass direct run files stored beside their prepared trees. Give the output to `just bench mix`.
"""

import argparse
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TypedDict

from benchmarks.issues.corpus import CORPUS_POLICY, task_dir
from benchmarks.issues.models import Split
from benchmarks.issues.runs import load, representatives, validate
from benchmarks.issues.sampling import split


class Source(TypedDict):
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
                row.get('split') != partition
                or split(row['repo']) != partition
                or row.get('mode') != 'run'
                or row.get('corpus_policy') != CORPUS_POLICY
                or not row.get('checked_count', False)
            ):
                raise ValueError(f'expected verified file counts on a direct {partition} run')
            groups.append(row)
            trees[row['repo'], row['id']] = task_dir(path.parent, row) / 'tree'
    for row in representatives(groups):
        root = trees[row['repo'], row['id']]
        if not root.is_dir():
            raise ValueError(f'prepare the missing tree for {row["repo"]}')
        yield Source(
            name=row['repo'], root=str(root.resolve()), base=row['base'], files=row['files'], bytes=row['bytes']
        )


class Args(argparse.Namespace):
    split: Split
    runs: list[Path]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['dev', 'test'], default='dev')
    parser.add_argument('runs', nargs='+', type=Path, help='balanced direct run JSONL files in their cache directories')
    args = parser.parse_args(namespace=Args())
    print(json.dumps(list(sources(args.runs, args.split)), indent=2))


if __name__ == '__main__':
    main()
