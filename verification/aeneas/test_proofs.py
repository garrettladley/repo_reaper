import subprocess
from pathlib import Path

import pytest
from rich.text import Text
from typer.testing import CliRunner

from verification.aeneas import proofs
from verification.aeneas.proofs import missing_axiom_reports, stale_diff

REPORT = "info: PostingsKernel/Axioms.lean:35:0: 'repo_reaper_postings_kernel.{}' depends on axioms: [{}]\n"
STANDARD = 'propext, Classical.choice, Quot.sound'


def test_every_theorem_needs_a_report_with_standard_axioms() -> None:
    intersect = REPORT.format('intersect_spec', STANDARD)
    assert missing_axiom_reports(intersect + REPORT.format('union_spec', STANDARD)) == []
    assert missing_axiom_reports(intersect) == ['union_spec']
    assert missing_axiom_reports(intersect + REPORT.format('union_spec', f'{STANDARD}, sorryAx')) == ['union_spec']


def test_any_difference_makes_the_generated_file_stale() -> None:
    assert stale_diff('a\nb\n', 'a\nb\n') == ''
    assert '-b\n+c\n' in stale_diff('a\nb\n', 'a\nc\n')
    assert stale_diff('a\n', 'a') != ''


@pytest.mark.parametrize(('update', 'written', 'status'), [(False, 'old\n', 1), (True, 'new\n', 0)])
def test_update_replaces_a_stale_translation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, update: bool, written: str, status: int
) -> None:
    generated = tmp_path / 'Generated.lean'
    generated.write_text('old\n', encoding='utf-8')
    monkeypatch.setattr(proofs, 'GENERATED', generated)
    monkeypatch.setattr(proofs, 'install_tools', lambda: None)
    monkeypatch.setattr(proofs, 'prepare_lake', lambda: None)
    monkeypatch.setattr(proofs, 'extract', lambda *_: 'new\n')
    build = REPORT.format('intersect_spec', STANDARD) + REPORT.format('union_spec', STANDARD)
    monkeypatch.setattr(proofs, 'lake_build', lambda *_, **__: subprocess.CompletedProcess([], 0, build))
    result = CliRunner().invoke(proofs.app, ['--update'] if update else [])
    assert result.exit_code == status
    assert generated.read_text(encoding='utf-8') == written
    if not update:
        assert '-old\n+new\n' in result.stdout
        assert 'error: PostingsKernel/Generated.lean is stale' in result.stderr


def test_cli_rejects_unknown_options() -> None:
    runner = CliRunner()
    help_text = runner.invoke(proofs.app, ['-h'])
    assert help_text.exit_code == 0
    assert '--update' in Text.from_ansi(help_text.stdout).plain
    assert runner.invoke(proofs.app, ['--no-update']).exit_code == 2
