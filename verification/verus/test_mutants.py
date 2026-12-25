import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from verification.verus import proofs
from verification.verus.cases import MUTANTS, Mutant
from verification.verus.mutants import failed_proof, mutate

SOURCE = '''\
fn first() {
    step(1);
}
impl Row {
    pub(crate) fn second<T>(x: T) {
        if x { step(1); }
        step(2);
    }
}
'''
PROOF = 'error: postcondition not satisfied\n'
VERDICT = 'verification results:: 3 verified, 1 errors\n'


class MutateTest(unittest.TestCase):
    def test_changes_only_the_named_function(self) -> None:
        self.assertEqual(mutate(SOURCE, Mutant('m', 'second', 'step(1)', r'step(\1)')),
                         SOURCE.replace('if x { step(1)', r'if x { step(\1)'))

    def test_rejects_mutations_that_do_not_apply_once(self) -> None:
        for function, before, after, message in (
                ('third', 'step(1)', 'step(3)', 'no function third'),
                ('first', 'step(2)', 'step(3)', 'occurs 0 times'),
                ('second', 'step(', 'stop(', 'occurs 2 times'),
                ('first', 'step(1)', 'step(1)', 'changes nothing')):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                mutate(SOURCE, Mutant('m', function, before, after))

    def test_every_case_applies_to_its_kernel(self) -> None:
        self.assertCountEqual(MUTANTS, proofs.KERNELS)
        names = [mutant.name for mutants in MUTANTS.values() for mutant in mutants]
        self.assertEqual(len(names), len(set(names)))
        for kernel, mutants in MUTANTS.items():
            for mutant in mutants:
                with self.subTest(mutant.name):
                    path = proofs.kernel_source(kernel) / f'{mutant.module}.rs'
                    mutate(path.read_text(encoding='utf-8'), mutant)


class FailedProofTest(unittest.TestCase):
    def test_returns_the_failed_proof(self) -> None:
        self.assertEqual(failed_proof(1, f'warning: unused\n{PROOF}{VERDICT}'), PROOF.strip())

    def test_rejects_every_other_outcome(self) -> None:
        for status, output in (
                (0, 'verification results:: 4 verified, 0 errors\n'),
                (0, PROOF + VERDICT),
                (1, PROOF),
                (1, VERDICT),
                (1, PROOF + 'verification results:: 4 verified, 0 errors\n'),
                (1, 'error[E0308]: mismatched types\n' + PROOF + VERDICT),
                (1, 'error: function body check: Resource limit (rlimit) exceeded\n' + VERDICT),
                (1, PROOF + 'error: while loop: resource limit exceeded\n' + VERDICT)):
            with self.subTest(output=output, status=status), self.assertRaises(ValueError):
                failed_proof(status, output)


class ProofsTest(unittest.TestCase):
    def test_command_keeps_the_strict_flags(self) -> None:
        command = proofs.command(Path('verus'), 'text', Path('src'))
        self.assertLessEqual({'--no-cheating', '--no-external-by-default'}, set(command))

    def test_install_checks_the_whole_archive_and_preserves_executable_bits(self) -> None:
        with TemporaryDirectory() as directory:
            binary = Path(directory, 'verus')
            binary.write_bytes(b'x' * (1 << 20) + b'end')
            binary.chmod(0o755)
            archive = Path(directory, 'verus.zip')
            with ZipFile(archive, 'w') as output:
                output.write(binary, 'release/verus')
            release = Path(directory, 'tools/release')
            proofs.fetch(archive.as_uri(), hashlib.sha256(archive.read_bytes()).hexdigest(), release)
            self.assertTrue(os.access(release / 'verus', os.X_OK))
            with self.assertRaisesRegex(SystemExit, 'sha256 mismatch'):
                proofs.fetch(archive.as_uri(), '0' * 64, release)
            self.assertEqual((release / 'verus').read_bytes(), binary.read_bytes())
            self.assertEqual(list(release.parent.iterdir()), [release])


if __name__ == '__main__':
    unittest.main()
