import math
from pathlib import Path
from typing import Literal

import pytest

from benchmarks.common.data import Record, checksums, decode, dumps, encode_jsonl, json_sha256, parse_json, read_jsonl


class Sample(Record):
    name: str
    lines: list[tuple[int, int]]
    score: float | None = None
    mode: Literal['run', 'agent'] | None = None


def test_nested_values_keep_unknown_fields() -> None:
    raw = {'name': 'a', 'lines': [[1, 2]], 'score': 1.5, 'extra': {'x': None}}
    record = decode(Sample, raw)
    assert record.lines == [(1, 2)]
    assert record.dump() == {'name': 'a', 'lines': [(1, 2)], 'score': 1.5, 'extra': {'x': None}}
    assert decode(Sample, {**raw, 'score': None}).score is None


def test_unset_fields_stay_absent_and_assignments_are_written() -> None:
    record = decode(Sample, {'name': 'a', 'lines': []})
    assert not record.has('score')
    assert dumps(record) == '{"name": "a", "lines": []}'
    record.mode = 'run'
    assert record.has('mode')
    assert dumps([record], 2) == '[\n  {\n    "name": "a",\n    "lines": [],\n    "mode": "run"\n  }\n]'


def test_output_keeps_json_dumps_formatting_and_hashes() -> None:
    record = decode(Sample, {'name': 'é', 'lines': [], 'score': math.inf})
    assert encode_jsonl([record, 'q']) == b'{"name": "\\u00e9", "lines": [], "score": Infinity}\n"q"\n'
    assert json_sha256(record) == json_sha256({'score': math.inf, 'lines': [], 'name': 'é'})


def test_errors_name_the_input() -> None:
    with pytest.raises(ValueError, match=r'^record: lines: Field required$'):
        decode(Sample, {'name': 'x'}, 'record')
    with pytest.raises(ValueError, match=r'^saved: Invalid JSON'):
        parse_json(Sample, '{"name":', 'saved')


@pytest.mark.parametrize(
    ('change', 'field'),
    [
        ({'name': None}, 'name'),
        ({'lines': [[1]]}, r'lines\[0\]'),
        ({'score': '1'}, 'score'),
        ({'lines': [[1, True]]}, r'lines\[0\]\[1\]'),
        ({'mode': 'other'}, 'mode'),
    ],
)
def test_mismatches_name_the_field(change: dict[str, object], field: str) -> None:
    with pytest.raises(ValueError, match=field):
        decode(Sample, {'name': 'a', 'lines': [[1, 2]], **change})


def test_jsonl_errors_have_a_line_number(tmp_path: Path) -> None:
    path = tmp_path / 'rows.jsonl'
    path.write_text('1\nnull\n')
    with pytest.raises(ValueError, match=r'rows\.jsonl:2: '):
        list(read_jsonl(int, path))


def test_checksums_reject_paths_and_repeats() -> None:
    row = 'a' * 64 + '  file.parquet'
    assert checksums([row]) == {'file.parquet': 'a' * 64}
    for rows in ([row, row], ['a' * 64 + '  ../file'], ['a  file']):
        with pytest.raises(ValueError):
            checksums(rows)
