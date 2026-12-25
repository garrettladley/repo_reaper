from pathlib import Path
import tempfile
from typing import Literal, Optional, TypedDict
import unittest

from benchmarks.common.data import checksums, decode, read_jsonl


class Required(TypedDict):
    name: str
    lines: list[tuple[int, int]]


class Record(Required, total=False):
    score: Optional[float]
    mode: Literal['run', 'agent']


class DecodeTest(unittest.TestCase):
    def test_nested_values_keep_unknown_fields(self) -> None:
        raw = dict(name='a', lines=[[1, 2]], score=1, extra={'x': None})
        self.assertEqual(decode(Record, raw), dict(name='a', lines=[(1, 2)], score=1, extra={'x': None}))
        self.assertIsNone(decode(Record, {**raw, 'score': None})['score'])

    def test_mismatches_name_the_field(self) -> None:
        valid = dict(name='a', lines=[[1, 2]])
        changes: list[tuple[dict[str, object], str]] = [
            (dict(name=None), 'name'), (dict(lines=[[1]]), r'lines\[0\]'), (dict(score='1'), 'score'),
            (dict(lines=[[1, True]]), r'lines\[0\]\[1\]'), (dict(mode='other'), 'mode')]
        for change, field in changes:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, field):
                decode(Record, {**valid, **change})
        with self.assertRaisesRegex(ValueError, 'missing lines'):
            decode(Record, dict(name='a'))

    def test_jsonl_errors_have_a_line_number(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'rows.jsonl'
            path.write_text('1\nnull\n')
            with self.assertRaisesRegex(ValueError, 'rows.jsonl:2: '):
                list(read_jsonl(int, path))

    def test_checksums_reject_paths_and_repeats(self) -> None:
        row = 'a' * 64 + '  file.parquet'
        self.assertEqual(checksums([row]), {'file.parquet': 'a' * 64})
        for rows in ([row, row], ['a' * 64 + '  ../file'], ['a  file']):
            with self.assertRaises(ValueError):
                checksums(rows)
