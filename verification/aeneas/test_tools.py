import hashlib
import sys
import tarfile
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import pytest
import typer

from verification.aeneas.tools import AENEAS_RELEASE, HERE, attempt, fetch, mathlib_imports, run, tool_environment


def test_ci_is_hidden_and_pinned_tools_come_first() -> None:
    env = tool_environment({'CI': 'true', 'PATH': '/usr/bin', 'HOME': '/home'})
    assert 'CI' not in env
    assert env['PATH'] == f'{env["ELAN_HOME"]}/bin:/usr/bin'
    assert env['HOME'] == '/home'


def test_lake_uses_the_same_aeneas_commit() -> None:
    assert f'rev = "{AENEAS_RELEASE.rsplit("-", 1)[1]}' in (HERE / 'lakefile.toml').read_text()


def test_output_is_combined_and_status_is_kept() -> None:
    script = "import sys; print('⊢ out', flush=True); print('err', file=sys.stderr); sys.exit(3)"
    result = attempt([sys.executable, '-X', 'utf8', '-c', script])
    assert (result.returncode, result.stdout) == (3, '⊢ out\nerr\n')


def test_a_failing_command_stops_the_run(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(typer.Exit) as stopped:
        run([sys.executable, '-c', 'raise SystemExit(3)'])
    assert stopped.value.exit_code == 1
    assert 'exited with status 3' in capsys.readouterr().err


class Archive(NamedTuple):
    work: Path
    tool: Path
    archive: Path
    dest: Path


@pytest.fixture
def archive(tmp_path: Path) -> Iterator[Archive]:
    tool = tmp_path / 'tool'
    tool.write_text('new')
    path = tmp_path / 'tool.tar.gz'
    with tarfile.open(path, 'w:gz') as tar:
        tar.add(tool, 'tool')
    dest = tmp_path / 'nightly-1.2'
    dest.mkdir()
    (dest / 'stale').touch()
    yield Archive(tmp_path, tool, path, dest)
    # Nothing is left behind beside the destination.
    assert sorted(tmp_path.iterdir()) == sorted([tool, path, dest])


def test_replaces_the_destination(archive: Archive) -> None:
    fetch(archive.archive.as_uri(), hashlib.sha256(archive.archive.read_bytes()).hexdigest(), archive.dest)
    assert [(path.name, path.read_text()) for path in archive.dest.iterdir()] == [('tool', 'new')]


def test_a_bad_checksum_installs_nothing(archive: Archive, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(typer.Exit):
        fetch(archive.archive.as_uri(), '0' * 64, archive.dest)
    assert 'error: sha256 mismatch' in capsys.readouterr().err
    assert [path.name for path in archive.dest.iterdir()] == ['stale']


def test_every_import_form_counts() -> None:
    source = """\
import Mathlib.Data.Nat
public import Mathlib.A
public meta import all Mathlib.B_1
import Aeneas.Std
-- import Mathlib.Comment
"""
    assert mathlib_imports(source) == {'Mathlib.Data.Nat', 'Mathlib.A', 'Mathlib.B_1'}
