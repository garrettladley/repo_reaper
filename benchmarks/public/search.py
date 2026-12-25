"""Run the CLI over prepared questions and write the predictions that each adapter scores."""

import argparse
import json
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Literal, TypedDict

from benchmarks.common.cli import BINARY
from benchmarks.common.data import encode_jsonl, parse_json, read_jsonl


class Question(TypedDict):
    id: str
    query: str


class RootedQuestion(Question):
    root: str


class Hit(TypedDict):
    path: str


class Args(argparse.Namespace):
    suite: Literal['cosqa', 'repoqa']
    questions: Path
    binary: Path


def cosqa(binary: Path, bundle: Path) -> Iterator[dict[str, object]]:
    """Rank up to 100 files per question in one batch. A failed batch stops the run."""
    questions = list(read_jsonl(Question, bundle / 'queries.jsonl'))
    command = [str(binary), '--batch', '--files', '-n', '100', '-d', str(bundle / 'corpus')]
    rows = subprocess.check_output(command, input=encode_jsonl(q['query'] for q in questions)).splitlines()
    if len(rows) != len(questions):
        raise ValueError('expected one response per question')
    for question, row in zip(questions, rows, strict=True):
        yield {'id': question['id'], 'paths': [hit['path'] for hit in parse_json(list[Hit], row)]}


def repoqa(binary: Path, questions: Path) -> Iterator[dict[str, object]]:
    """Return 50 passages per question from its own repository. A failed search is a miss."""
    for question in read_jsonl(RootedQuestion, questions):
        proc = subprocess.run(
            [str(binary), '--json', '-n', '50', '-d', question['root'], '--', question['query']],
            stdout=subprocess.PIPE,
            check=False,
        )
        if proc.returncode in (0, 1):
            yield {'id': question['id'], 'status': 'complete', 'results': parse_json(list[object], proc.stdout)}
        else:
            yield {'id': question['id'], 'status': 'error'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', choices=['cosqa', 'repoqa'])
    parser.add_argument('questions', type=Path, help='prepared CoSQA directory or RepoQA request JSONL')
    parser.add_argument('--binary', type=Path, default=BINARY)
    args = parser.parse_args(namespace=Args())
    for row in (cosqa if args.suite == 'cosqa' else repoqa)(args.binary, args.questions):
        print(json.dumps(row))


if __name__ == '__main__':
    main()
