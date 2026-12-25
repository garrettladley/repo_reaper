import json
import tempfile
from pathlib import Path

import pytest

from benchmarks.common.data import dumps, parse_json
from benchmarks.common.process import Measurement
from benchmarks.generated.fixture import Example
from benchmarks.timing import regex_batch as batch


def test_order_quoting_and_metacharacters() -> None:
    examples = [
        Example(query_shape='identifier', query='ID$0'),
        Example(query_shape='navigational', query='"a.(β)* | [c]\\?+"'),
    ]
    lines = batch.payload(examples, 2).splitlines()
    assert [json.loads(line) for line in lines] == [r'ID\$0', r'a\.\(β\)\* \| \[c\]\\\?\+']
    for count in [0, 3]:
        with pytest.raises(ValueError):
            batch.payload(examples, count)
    with pytest.raises(ValueError):
        batch.pattern(Example(query_shape='navigational', query='invalid'))
    with pytest.raises(ValueError, match='mixed source'):
        batch.pattern(Example(query_shape='other', query='x'))


def test_counts_misses_and_checks_output_before_timing(monkeypatch: pytest.MonkeyPatch) -> None:
    with tempfile.TemporaryFile() as source:
        source.write(b'[]\n[{},{}]\n')
        summary = batch.warmup(['cat'], source, 2)
        assert (summary.hits, summary.nonempty) == (2, 1)
        with pytest.raises(RuntimeError):
            batch.warmup(['cat'], source, 3)
    outputs = iter([summary, batch.Output(output_hash='x', hits=2, nonempty=1)])
    monkeypatch.setattr(batch, 'warmup', lambda *_args: next(outputs))
    with pytest.raises(ValueError, match='changed regex output'):
        batch.benchmark(Path(), b'"foo"\n', [Path('a'), Path('b')], 1)


def test_rows_keep_their_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    reference = batch.Output(output_hash='h', hits=2, nonempty=1)
    monkeypatch.setattr(batch, 'warmup', lambda *_args: reference)
    measured = Measurement(samples=[{'ms': 1.0}], median={'ms': 1.0})
    monkeypatch.setattr(batch, 'interleave', lambda commands, *_args, **_kwargs: [measured for _ in commands])
    (row,) = batch.benchmark(Path('root'), b'"foo"\n', [Path('a')], 1)
    assert parse_json(dict[str, object], dumps(row)) == {
        'binary': 'a',
        'queries': 1,
        'input_hash': '464f0da35dc95dc2dc0bc4c84904197cb0f035eed8e08839a01515320c76c832',
        'output_hash': 'h',
        'hits': 2,
        'nonempty': 1,
        'samples': [{'ms': 1.0}],
        'median': {'ms': 1.0},
    }
