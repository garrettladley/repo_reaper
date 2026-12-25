import json
import re
import subprocess
from pathlib import Path

import pytest
import typer
from pydantic import ValidationError
from typer.testing import CliRunner

from verification import doc_check
from verification.doc_check import SKIPPED, Package, has_example, libraries, missing_examples

TEXT = '```text\noutput\n```\n'


@pytest.mark.parametrize('info', ['', 'rust', 'rust,edition2024', 'should_panic', 'compile_fail', 'standalone_crate'])
def test_rust_fences_with_content_count(info: str) -> None:
    assert has_example(f'{TEXT}~~~{info}\nassert!(true);\n~~~')


@pytest.mark.parametrize('docs', [None, TEXT, '```\n\n```', '```rust\nunclosed', '```ignore\nx\n```'])
def test_other_fences_do_not_count(docs: str | None) -> None:
    assert not has_example(docs)


def test_skipped_examples_in_source() -> None:
    for line in ('/// ```ignore', ' //! ~~~rust,no_run', '///```ignore-x86_64'):
        assert SKIPPED.search(line)
    assert not SKIPPED.search('/// ```rust\n/// ignore();\n/// ```')


def item(number: int, kind: str, value: object = None) -> dict[str, object]:
    return {
        'id': number,
        'name': kind,
        'inner': {kind: value},
        'docs': None,
        'span': {'filename': 'lib.rs', 'begin': [number, 0]},
    }


def write_crate(path: Path, items: list[dict[str, object]]) -> None:
    path.write_text(json.dumps({'root': 1, 'index': {str(x['id']): x for x in items}}), encoding='utf-8')


def test_trait_impls_inherit_examples_but_inherent_methods_need_their_own(tmp_path: Path) -> None:
    items = [
        item(1, 'module'),
        item(2, 'module'),
        item(3, 'struct'),
        item(4, 'impl', {'trait': {}, 'items': [5], 'is_unsafe': False}),
        item(5, 'function'),
        item(6, 'impl', {'trait': None, 'items': [7]}),
        item(7, 'function'),
    ]
    path = tmp_path / 'lib.json'
    write_crate(path, items)
    assert list(missing_examples(path)) == ['lib.rs:1: module', 'lib.rs:3: struct', 'lib.rs:7: function']


def test_rustdoc_fields_are_checked_strictly(tmp_path: Path) -> None:
    path = tmp_path / 'lib.json'
    write_crate(path, [item(1, 'module'), item(2, 'impl', {'trait': None, 'items': ['3']})])
    with pytest.raises(ValidationError, match=re.escape('items.0')):
        list(missing_examples(path))
    write_crate(path, [{**item(1, 'module'), 'id': '1'}])
    with pytest.raises(ValidationError, match=re.escape('index.1.id')):
        list(missing_examples(path))


def packages() -> list[Package]:
    return [
        Package.model_validate(package)
        for package in [
            {
                'name': 'repo-reaper-a',
                'targets': [
                    {'name': 'renamed', 'kind': ['lib'], 'doc': True, 'doctest': True, 'edition': '2024'},
                    {'name': 'cli', 'kind': ['bin'], 'doc': True, 'doctest': False},
                ],
            },
            {'name': 'repo-reaper-b', 'targets': [{'name': 'b', 'kind': ['lib'], 'doc': True, 'doctest': True}]},
        ]
    ]


def test_use_cargo_target_names_and_reject_disabled_doctests_across_the_workspace(
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = packages()
    assert libraries(workspace, '') == {'repo-reaper-a': 'renamed', 'repo-reaper-b': 'b'}
    assert libraries(workspace, 'a') == {'repo-reaper-a': 'renamed'}
    with pytest.raises(typer.Exit):
        libraries(workspace, 'unknown')
    assert "error: no matching workspace library for 'unknown'" in capsys.readouterr().err
    workspace[1].targets[0].doctest = False
    with pytest.raises(typer.Exit):
        libraries(workspace, 'a')
    assert 'error: repo-reaper-b must enable documentation and doctests' in capsys.readouterr().err


def test_cli_help_and_usage() -> None:
    runner = CliRunner()
    assert runner.invoke(doc_check.app, ['-h']).exit_code == 0
    assert runner.invoke(doc_check.app, ['a', 'b']).exit_code == 2


def test_a_failed_cargo_keeps_its_status(monkeypatch: pytest.MonkeyPatch) -> None:
    def cargo(command: list[str], **_: object) -> subprocess.CompletedProcess[bytes]:
        raise subprocess.CalledProcessError(101, command)

    monkeypatch.setattr(doc_check.subprocess, 'run', cargo)
    assert CliRunner().invoke(doc_check.app, ['']).exit_code == 101


def test_unknown_crate_fails_after_reading_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    metadata = json.dumps({'packages': [package.model_dump() for package in packages()], 'version': 1})

    def cargo(command: list[str], **_: object) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(command, 0, metadata.encode())

    monkeypatch.setattr(doc_check.subprocess, 'run', cargo)
    result = CliRunner().invoke(doc_check.app, ['unknown'])
    assert (result.exit_code, result.stdout) == (1, '')
    assert "error: no matching workspace library for 'unknown'" in result.stderr
