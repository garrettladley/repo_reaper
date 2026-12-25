"""Run the CLI over prepared questions and write the predictions that each adapter scores."""

import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Literal, assert_never

import typer

from benchmarks.common.cli import BINARY, command, emit
from benchmarks.common.data import Record, encode_jsonl, parse_json, read_jsonl


class Question(Record):
    id: str
    query: str


class RootedQuestion(Question):
    root: str


class Hit(Record):
    path: str


class Ranking(Record):
    """Files for one CoSQA question, best first."""

    id: str
    paths: list[str]


class Passages(Record):
    """Passages for one RepoQA question, or a failed search without results."""

    id: str
    status: Literal['complete', 'error']
    results: list[object] | None = None


def cosqa(binary: Path, bundle: Path) -> Iterator[Ranking]:
    """Rank up to 100 files per question in one batch. A failed batch stops the run."""
    questions = list(read_jsonl(Question, bundle / 'queries.jsonl'))
    command = [str(binary), '--batch', '--files', '-n', '100', '-d', str(bundle / 'corpus')]
    rows = subprocess.check_output(command, input=encode_jsonl(q.query for q in questions)).splitlines()
    if len(rows) != len(questions):
        raise ValueError('expected one response per question')
    for question, row in zip(questions, rows, strict=True):
        yield Ranking(id=question.id, paths=[hit.path for hit in parse_json(list[Hit], row)])


def repoqa(binary: Path, questions: Path) -> Iterator[Passages]:
    """Return 50 passages per question from its own repository. A failed search is a miss."""
    for question in read_jsonl(RootedQuestion, questions):
        proc = subprocess.run(
            [str(binary), '--json', '-n', '50', '-d', question.root, '--', question.query],
            stdout=subprocess.PIPE,
            check=False,
        )
        if proc.returncode in (0, 1):
            yield Passages(id=question.id, status='complete', results=parse_json(list[object], proc.stdout))
        else:
            yield Passages(id=question.id, status='error')


def main(
    suite: Literal['cosqa', 'repoqa'],
    questions: Annotated[Path, typer.Argument(help='prepared CoSQA directory or RepoQA request JSONL')],
    binary: Annotated[Path, typer.Option()] = BINARY,
) -> None:
    rows: Iterator[Record]
    match suite:
        case 'cosqa':
            rows = cosqa(binary, questions)
        case 'repoqa':
            rows = repoqa(binary, questions)
        case _:
            assert_never(suite)
    for row in rows:
        emit(row)


app = command(main, __doc__)

if __name__ == '__main__':
    app()
