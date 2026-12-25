import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.issues.agent import path_stream, replay, suggest


class SuggestTest(unittest.TestCase):
    def test_only_issue_reaches_the_selector(self) -> None:
        with patch('benchmarks.issues.agent.subprocess.run') as proc:
            proc.return_value = subprocess.CompletedProcess([], 0, b'["foo","bar"]')
            self.assertEqual(suggest(Path('rr'), '--leading-flag', 10), ['foo', 'bar'])
            self.assertEqual(proc.call_args.args[0], ['rr', '--suggest', '--json', '-n3', '--', '--leading-flag'])
            for bad in [b'["a","a"]', b'[null]', b'[""]', b'["a","b","c","d"]', b'[]']:
                proc.return_value = subprocess.CompletedProcess([], 0, bad)
                with self.assertRaises(ValueError):
                    suggest(Path('rr'), 'select terms', 10)


@unittest.skipUnless(shutil.which('rg'), 'needs ripgrep')
class AgentTest(unittest.TestCase):
    def test_nul_framing_and_union_match_json_on_unusual_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / '.a\nb').write_text('--no-ignore\nabc()')
            (root / 'a b').write_text('abc() abc()')
            (root / '-x').write_text('abc\n')
            cases: list[tuple[list[str], set[str]]] = [
                ([], set()),
                (['missing'], set()),
                (['abc()', '--no-ignore'], {'.a\nb', 'a b'}),
            ]
            for words, expected in cases:
                with tempfile.TemporaryFile() as stream:
                    names, _ = path_stream(root, words, stream, 30)
                    self.assertEqual(names, expected)
                    raw = stream.read()
                    self.assertEqual(raw.endswith(b'\0'), bool(expected))
                    self.assertEqual(raw.count(b'\0'), len(expected))
                with tempfile.TemporaryFile() as stream:
                    self.assertEqual(names, set(replay(root, words, stream, 30)[0]))

    def test_combines_independent_steps_without_shell_or_pattern_syntax(self) -> None:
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

    def test_no_shell_expansion_or_empty_trace(self) -> None:
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryFile() as stream:
            root = Path(directory)
            (root / 'sample.txt').write_text('just text')
            names, seen, _ = replay(root, ['$(echo)', '.*'], stream, 30)
            self.assertEqual((names, seen), ([], [0, 0]))
            self.assertTrue(stream.read())
