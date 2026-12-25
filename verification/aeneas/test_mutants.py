import unittest

from verification.aeneas.mutants import KERNEL, MUTANTS, failed_theorems, mutate
from verification.aeneas.tools import HERE, REPO

PROOFS = '''\
import Kernel
theorem first (n : Nat) :
    n = n := by
  rfl

theorem second : True := by
  trivial
'''
FOOTER = 'error: Lean exited with code 1\nerror: build failed\n'


def error(line: int, message: str = 'unsolved goals') -> str:
    return f'error: PostingsKernel/Proofs.lean:{line}:2: {message}\n'


class MutationTest(unittest.TestCase):
    def test_every_mutant_applies_and_names_a_theorem(self) -> None:
        source = (REPO / KERNEL / 'src/lib.rs').read_text()
        proofs = (HERE / 'PostingsKernel/Proofs.lean').read_text(encoding='utf-8')
        self.assertEqual(len({mutate(source, mutant) for mutant in MUTANTS} - {source}), 4)
        for mutant in MUTANTS:
            self.assertRegex(proofs, rf'(?m)^theorem {mutant.theorem} ')

    def test_the_text_must_occur_once(self) -> None:
        for source in ('', MUTANTS[0].before * 2):
            with self.assertRaisesRegex(ValueError, 'occurs'):
                mutate(source, MUTANTS[0])


class FailedTheoremsTest(unittest.TestCase):
    def test_errors_map_to_the_enclosing_theorem(self) -> None:
        self.assertEqual(failed_theorems(error(2) + error(4) + FOOTER, PROOFS), {'first'})
        self.assertEqual(failed_theorems(error(4) + error(6) + FOOTER, PROOFS), {'first', 'second'})
        self.assertEqual(failed_theorems(FOOTER, PROOFS), set())

    def test_other_failures_do_not_count(self) -> None:
        for log, reason in ((error(1), 'before the first theorem'),
                            (error(4, 'Unknown identifier `union_loop`'), 'went missing'),
                            ('error: PostingsKernel/Generated.lean:9:0: bad\n', 'outside the proofs'),
                            ('error: build failed: disk full\n', 'outside the proofs')):
            with self.subTest(log), self.assertRaisesRegex(ValueError, reason):
                failed_theorems(error(4) + log + FOOTER, PROOFS)
