import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from benchmarks.public import search
from benchmarks.timing import stress


def test_snippet_batches_keep_question_order_and_reject_short_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    questions = [{'id': 'a', 'query': 'first'}, {'id': 'b', 'query': 'second'}]
    (tmp_path / 'queries.jsonl').write_text(''.join(json.dumps(q) + '\n' for q in questions))
    rows = [[{'path': 'x', 'score': 1}], []]
    output = ''.join(json.dumps(row) + '\n' for row in rows).encode()
    inputs: list[object] = []

    def check_output(_command: list[str], *, input: bytes) -> bytes:
        inputs.append(input)
        return output

    monkeypatch.setattr(search.subprocess, 'check_output', check_output)
    assert [row.dump() for row in search.cosqa(Path('rr'), tmp_path)] == [
        {'id': 'a', 'paths': ['x']},
        {'id': 'b', 'paths': []},
    ]
    assert inputs == [b'"first"\n"second"\n']
    monkeypatch.setattr(search.subprocess, 'check_output', lambda *_, **__: b'[]\n')
    with pytest.raises(ValueError, match='one response per question'):
        list(search.cosqa(Path('rr'), tmp_path))


def test_repository_searches_record_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    questions = tmp_path / 'questions.jsonl'
    questions.write_text(''.join(json.dumps({'id': i, 'query': '-q', 'root': 'tree'}) + '\n' for i in 'abc'))
    replies = iter(
        subprocess.CompletedProcess([], code, out) for code, out in [(0, b'[{"path": "x"}]'), (1, b'[]'), (2, b'')]
    )
    commands: list[list[str]] = []

    def run(command: list[str], **_: object) -> subprocess.CompletedProcess[bytes]:
        commands.append(command)
        return next(replies)

    monkeypatch.setattr(search.subprocess, 'run', run)
    rows = list(search.repoqa(Path('rr'), questions))
    assert [row.dump() for row in rows] == [
        {'id': 'a', 'status': 'complete', 'results': [{'path': 'x'}]},
        {'id': 'b', 'status': 'complete', 'results': []},
        {'id': 'c', 'status': 'error'},
    ]
    assert commands[-1][-2:] == ['--', '-q']


def test_cli_writes_one_json_line_per_question(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    questions = tmp_path / 'questions.jsonl'
    questions.write_text(json.dumps({'id': 'a', 'query': 'q', 'root': 'tree'}) + '\n')
    monkeypatch.setattr(search.subprocess, 'run', lambda *_, **__: subprocess.CompletedProcess([], 2, b''))
    result = CliRunner().invoke(search.app, ['repoqa', str(questions), '--binary', 'rr'])
    assert result.exit_code == 0
    assert result.stdout == '{"id": "a", "status": "error"}\n'
    assert CliRunner().invoke(search.app, ['other', str(questions)]).exit_code == 2
    assert CliRunner().invoke(search.app, ['-h']).exit_code == 0


def test_stress_binaries_are_sparse_and_large(tmp_path: Path) -> None:
    stress.binaries(tmp_path)
    assert [(tmp_path / f'archive{i}').stat().st_size for i in range(4)] == [64 << 20] * 4
    assert (tmp_path / 'visible.txt').read_text() == 'reschedule_service_process'
