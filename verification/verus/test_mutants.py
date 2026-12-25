import hashlib
import os
from pathlib import Path
from zipfile import ZipFile

import pytest
import typer
from typer.testing import CliRunner

from verification.verus import mutants, proofs
from verification.verus.cases import MUTANTS, Mutant
from verification.verus.mutants import failed_proof, mutate

SOURCE = """\
fn first() {
    step(1);
}
impl Row {
    pub(crate) fn second<T>(x: T) {
        if x { step(1); }
        step(2);
    }
}
"""
PROOF = 'error: postcondition not satisfied\n'
VERDICT = 'verification results:: 3 verified, 1 errors\n'


def test_changes_only_the_named_function() -> None:
    assert mutate(SOURCE, Mutant('m', 'second', 'step(1)', r'step(\1)')) == SOURCE.replace(
        'if x { step(1)', r'if x { step(\1)'
    )


@pytest.mark.parametrize(
    ('function', 'before', 'after', 'message'),
    [
        ('third', 'step(1)', 'step(3)', 'no function third'),
        ('first', 'step(2)', 'step(3)', 'occurs 0 times'),
        ('second', 'step(', 'stop(', 'occurs 2 times'),
        ('first', 'step(1)', 'step(1)', 'changes nothing'),
    ],
)
def test_rejects_mutations_that_do_not_apply_once(function: str, before: str, after: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        mutate(SOURCE, Mutant('m', function, before, after))


def test_every_kernel_has_uniquely_named_cases() -> None:
    assert sorted(MUTANTS) == sorted(proofs.KERNELS)
    names = [mutant.name for mutants in MUTANTS.values() for mutant in mutants]
    assert len(names) == len(set(names))


@pytest.mark.parametrize(
    ('kernel', 'mutant'),
    [(kernel, mutant) for kernel, cases in MUTANTS.items() for mutant in cases],
    ids=lambda case: case.name if isinstance(case, Mutant) else case,
)
def test_every_case_applies_to_its_kernel(kernel: str, mutant: Mutant) -> None:
    path = proofs.kernel_source(kernel) / f'{mutant.module}.rs'
    mutate(path.read_text(encoding='utf-8'), mutant)


def test_returns_the_failed_proof() -> None:
    assert failed_proof(1, f'warning: unused\n{PROOF}{VERDICT}') == PROOF.strip()


@pytest.mark.parametrize(
    ('status', 'output'),
    [
        (0, 'verification results:: 4 verified, 0 errors\n'),
        (0, PROOF + VERDICT),
        (1, PROOF),
        (1, VERDICT),
        (1, PROOF + 'verification results:: 4 verified, 0 errors\n'),
        (1, 'error[E0308]: mismatched types\n' + PROOF + VERDICT),
        (1, 'error: function body check: Resource limit (rlimit) exceeded\n' + VERDICT),
        (1, PROOF + 'error: while loop: resource limit exceeded\n' + VERDICT),
    ],
)
def test_rejects_every_other_outcome(status: int, output: str) -> None:
    with pytest.raises(ValueError):
        failed_proof(status, output)


def test_command_keeps_the_strict_flags() -> None:
    command = proofs.command(Path('verus'), 'text', Path('src'))
    assert {'--no-cheating', '--no-external-by-default'} <= set(command)


def test_install_checks_the_whole_archive_and_preserves_executable_bits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    binary = tmp_path / 'verus'
    binary.write_bytes(b'x' * (1 << 20) + b'end')
    binary.chmod(0o755)
    archive = tmp_path / 'verus.zip'
    with ZipFile(archive, 'w') as output:
        output.write(binary, 'release/verus')
    release = tmp_path / 'tools/release'
    proofs.fetch(archive.as_uri(), hashlib.sha256(archive.read_bytes()).hexdigest(), release)
    assert os.access(release / 'verus', os.X_OK)
    with pytest.raises(typer.Exit):
        proofs.fetch(archive.as_uri(), '0' * 64, release)
    assert 'error: sha256 mismatch' in capsys.readouterr().err
    assert (release / 'verus').read_bytes() == binary.read_bytes()
    assert list(release.parent.iterdir()) == [release]


def test_mutants_report_every_survivor(monkeypatch: pytest.MonkeyPatch) -> None:
    cases = {'plan': [Mutant('caught', 'f', 'a', 'b'), Mutant('survived', 'f', 'a', 'c')]}

    def check(_verus: Path, _kernel: str, mutant: Mutant) -> str:
        if mutant.name == 'survived':
            raise ValueError('mutant verifies')
        return PROOF.strip()

    monkeypatch.setattr(mutants, 'MUTANTS', cases)
    monkeypatch.setattr(mutants.proofs, 'check', lambda: Path('verus'))
    monkeypatch.setattr(mutants, 'check', check)
    result = CliRunner().invoke(mutants.app, [])
    assert result.exit_code == 1
    assert result.stdout == f'ok    caught: {PROOF.strip()}\nFAIL  survived: mutant verifies\n'
    assert result.stderr == 'error: 1 mutant checks failed\n'


def test_cli_takes_no_arguments() -> None:
    runner = CliRunner()
    for app in (mutants.app, proofs.app):
        assert runner.invoke(app, ['-h']).exit_code == 0
        assert runner.invoke(app, ['extra']).exit_code == 2
