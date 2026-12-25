import tempfile
import unittest
from pathlib import Path
from typing import Literal, TypedDict

from benchmarks.common.data import checksums, decode, read_jsonl


class Required(TypedDict):
    name: str
    lines: list[tuple[int, int]]


class Record(Required, total=False):
    score: float | None
    mode: Literal['run', 'agent']


class DecodeTest(unittest.TestCase):
    def test_nested_values_keep_unknown_fields(self) -> None:
        raw = {'name': 'a', 'lines': [[1, 2]], 'score': 1, 'extra': {'x': None}}
        self.assertEqual(decode(Record, raw), {'name': 'a', 'lines': [(1, 2)], 'score': 1, 'extra': {'x': None}})
        self.assertIsNone(decode(Record, {**raw, 'score': None})['score'])

    def test_typed_dict_rejects_non_string_field_names(self) -> None:
        with self.assertRaisesRegex(ValueError, 'record'):
            decode(Record, {'name': 'x', 'lines': [], 1: 'invalid'}, 'record')

    def test_mismatches_name_the_field(self) -> None:
        valid = {'name': 'a', 'lines': [[1, 2]]}
        changes: list[tuple[dict[str, object], str]] = [
            ({'name': None}, 'name'),
            ({'lines': [[1]]}, r'lines\[0\]'),
            ({'score': '1'}, 'score'),
            ({'lines': [[1, True]]}, r'lines\[0\]\[1\]'),
            ({'mode': 'other'}, 'mode'),
        ]
        for change, field in changes:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, field):
                decode(Record, {**valid, **change})
        with self.assertRaisesRegex(ValueError, 'missing lines'):
            decode(Record, {'name': 'a'})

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
