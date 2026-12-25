import re

import pytest
from typer.testing import CliRunner

from verification.aeneas import mutants
from verification.aeneas.mutants import KERNEL, MUTANTS, failed_theorems, mutate
from verification.aeneas.tools import HERE, REPO

PROOFS = """\
import Kernel
theorem first (n : Nat) :
    n = n := by
  rfl

theorem second : True := by
  trivial
"""
FOOTER = 'error: Lean exited with code 1\nerror: build failed\n'


def error(line: int, message: str = 'unsolved goals') -> str:
    return f'error: PostingsKernel/Proofs.lean:{line}:2: {message}\n'


def test_every_mutant_applies_and_names_a_theorem() -> None:
    source = (REPO / KERNEL / 'src/lib.rs').read_text()
    proofs = (HERE / 'PostingsKernel/Proofs.lean').read_text(encoding='utf-8')
    assert len({mutate(source, mutant) for mutant in MUTANTS} - {source}) == 4
    for mutant in MUTANTS:
        assert re.search(rf'(?m)^theorem {mutant.theorem} ', proofs)


@pytest.mark.parametrize('source', ['', MUTANTS[0].before * 2])
def test_the_text_must_occur_once(source: str) -> None:
    with pytest.raises(ValueError, match='occurs'):
        mutate(source, MUTANTS[0])


def test_errors_map_to_the_enclosing_theorem() -> None:
    assert failed_theorems(error(2) + error(4) + FOOTER, PROOFS) == {'first'}
    assert failed_theorems(error(4) + error(6) + FOOTER, PROOFS) == {'first', 'second'}
    assert failed_theorems(FOOTER, PROOFS) == set()


@pytest.mark.parametrize(
    ('log', 'reason'),
    [
        (error(1), 'before the first theorem'),
        (error(4, 'Unknown identifier `union_loop`'), 'went missing'),
        ('error: PostingsKernel/Generated.lean:9:0: bad\n', 'outside the proofs'),
        ('error: build failed: disk full\n', 'outside the proofs'),
    ],
)
def test_other_failures_do_not_count(log: str, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        failed_theorems(error(4) + log + FOOTER, PROOFS)


def test_cli_takes_no_arguments() -> None:
    runner = CliRunner()
    assert runner.invoke(mutants.app, ['-h']).exit_code == 0
    assert runner.invoke(mutants.app, ['--update']).exit_code == 2
