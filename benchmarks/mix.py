#!/usr/bin/env python3
"""Select one isolated development revision per project for a mixed source tree."""
import argparse
import json
from pathlib import Path

from measure_repos import representatives
from report import load, validate
from swebench import CORPUS_POLICY, split, task_dir


def sources(paths):
    groups = []
    for path in paths:
        rows = load(path)
        validate(rows)
        for row in rows.values():
            if (row.get('split') != 'dev' or split(row['repo']) != 'dev'
                    or row.get('mode') != 'run' or row.get('corpus_policy') != CORPUS_POLICY
                    or not row.get('checked_count')):
                raise ValueError('expected verified file counts on a direct development run')
            groups.append({**row, 'tree': task_dir(path.parent, row) / 'tree'})
    for row in representatives(groups):
        root = row['tree']
        if not root.is_dir():
            raise ValueError(f'prepare the missing tree for {row["repo"]}')
        yield dict(name=row['repo'], root=str(root.resolve()), base=row['base'],
                   files=row['files'], bytes=row['bytes'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path,
                        help='balanced direct run JSONL files in their cache directories')
    print(json.dumps(list(sources(parser.parse_args().runs)), indent=2))
