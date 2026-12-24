import json
from pathlib import Path
import shutil
import tempfile
import unittest

from agent import replay


@unittest.skipUnless(shutil.which('rg'), 'needs ripgrep')
class AgentTest(unittest.TestCase):
    def test_combines_independent_steps_without_shell_or_pattern_syntax(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryFile() as stream:
            root = Path(directory)
            (root / 'z').write_text('header\nabc()\n--no-ignore\ntail')
            (root / 'b').write_text('header\nabc() abc() abc()')
            (root / 'x').write_text('abc abc $(no)\n')
            names, seen, _ = replay(root, ['abc()', '--no-ignore', 'does_not_exist'], stream, 30)
            self.assertEqual(names, ['b', 'z'])
            self.assertEqual(seen, [2, 2, 2])
            events = [json.loads(line) for line in stream]
            self.assertEqual(sum(e['type'] == 'summary' for e in events), 3)
            self.assertTrue(any(e['type'] == 'context' for e in events))

    def test_no_shell_expansion_or_empty_trace(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryFile() as stream:
            root = Path(directory)
            (root / 'sample.txt').write_text('just text')
            names, seen, _ = replay(root, ['$(echo)', '.*'], stream, 30)
            self.assertEqual((names, seen), ([], [0, 0]))
            self.assertTrue(stream.read())


if __name__ == '__main__':
    unittest.main()
