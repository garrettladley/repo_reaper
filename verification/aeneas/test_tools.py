import hashlib
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from typing import override

from verification.aeneas.tools import AENEAS_RELEASE, HERE, attempt, fetch, mathlib_imports, run, tool_environment


class EnvironmentTest(unittest.TestCase):
    def test_ci_is_hidden_and_pinned_tools_come_first(self) -> None:
        env = tool_environment({'CI': 'true', 'PATH': '/usr/bin', 'HOME': '/home'})
        self.assertNotIn('CI', env)
        self.assertEqual(env['PATH'], f'{env["ELAN_HOME"]}/bin:/usr/bin')
        self.assertEqual(env['HOME'], '/home')

    def test_lake_uses_the_same_aeneas_commit(self) -> None:
        self.assertIn(f'rev = "{AENEAS_RELEASE.rsplit("-", 1)[1]}', (HERE / 'lakefile.toml').read_text())


class CommandTest(unittest.TestCase):
    def test_output_is_combined_and_status_is_kept(self) -> None:
        script = "import sys; print('⊢ out', flush=True); print('err', file=sys.stderr); sys.exit(3)"
        result = attempt([sys.executable, '-X', 'utf8', '-c', script])
        self.assertEqual((result.returncode, result.stdout), (3, '⊢ out\nerr\n'))

    def test_a_failing_command_stops_the_run(self) -> None:
        with self.assertRaisesRegex(SystemExit, 'exited with status 3'):
            run([sys.executable, '-c', 'raise SystemExit(3)'])


class FetchTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)
        (self.work / 'tool').write_text('new')
        self.archive = self.work / 'tool.tar.gz'
        with tarfile.open(self.archive, 'w:gz') as tar:
            tar.add(self.work / 'tool', 'tool')
        self.dest = self.work / 'nightly-1.2'
        self.dest.mkdir()
        (self.dest / 'stale').touch()

    @override
    def tearDown(self) -> None:
        self.assertCountEqual(self.work.iterdir(), [self.work / 'tool', self.archive, self.dest])

    def test_replaces_the_destination(self) -> None:
        fetch(self.archive.as_uri(), hashlib.sha256(self.archive.read_bytes()).hexdigest(), self.dest)
        self.assertEqual([(path.name, path.read_text()) for path in self.dest.iterdir()], [('tool', 'new')])

    def test_a_bad_checksum_installs_nothing(self) -> None:
        with self.assertRaisesRegex(SystemExit, 'sha256 mismatch'):
            fetch(self.archive.as_uri(), '0' * 64, self.dest)
        self.assertEqual([path.name for path in self.dest.iterdir()], ['stale'])


class ImportTest(unittest.TestCase):
    def test_every_import_form_counts(self) -> None:
        source = """\
import Mathlib.Data.Nat
public import Mathlib.A
public meta import all Mathlib.B_1
import Aeneas.Std
-- import Mathlib.Comment
"""
        self.assertEqual(mathlib_imports(source), {'Mathlib.Data.Nat', 'Mathlib.A', 'Mathlib.B_1'})
