import json
import subprocess
from pathlib import Path

import pytest

from benchmarks.common.data import decode
from benchmarks.generated.fixture import Example, Fixture
from benchmarks.timing import pgo


def test_training_queries_are_label_independent(monkeypatch: pytest.MonkeyPatch) -> None:
    choices = [Example(query=f'where is find_key_value_{i} defined', query_shape='identifier') for i in range(16)]
    fixture = Fixture(examples=choices, local_root='src')
    monkeypatch.setattr(pgo.subprocess, 'check_output', lambda *_args, **_kwargs: b'probe')
    rows = list(pgo.requests(fixture, Path('index')))
    labeled: list[dict[str, object]] = [row.dump() | {'relevant': ['other']} for row in choices]
    relabeled = decode(Fixture, {'examples': labeled, 'local_root': 'src'})
    assert rows == list(pgo.requests(relabeled, Path('index')))
    assert pgo.TRAIN_SEED != pgo.CHECK_SEED
    assert len({r[0] for r in rows}) == 13
    for name, args, data, count in rows:
        if '--batch' in args:
            requests = list(map(json.loads, data.splitlines()))
            assert count == len(requests)
            assert count == (12 if name == 'frozen' else len(choices))


REPLIES = dict(
    identifier=['a'],
    build=['a'],
    validate=['a'],
    ranked=['a', 'b', 'c'],
    frozen=['a', 'b'],
    regex=['d'],
    **{'regex-batch': ['d', 'e']},
)


def test_comparison_accepts_equivalent_paths() -> None:
    pgo.validate(REPLIES)


@pytest.mark.parametrize('name', list(REPLIES))
def test_comparison_checks_all_equivalent_paths(name: str) -> None:
    changed = REPLIES[name].copy()
    changed[-1 if name == 'frozen' else 0] = 'x'
    with pytest.raises(ValueError):
        pgo.validate({**REPLIES, name: changed})


@pytest.mark.parametrize('stdout', [b'', b'[]', b'{}', b'[0]\n[0]', b'malformed'])
def test_empty_missing_or_wrong_response_is_rejected(monkeypatch: pytest.MonkeyPatch, stdout: bytes) -> None:
    result = subprocess.CompletedProcess([], 0, stdout)
    monkeypatch.setattr(pgo.subprocess, 'run', lambda *_args, **_kwargs: result)
    monkeypatch.setattr(pgo, 'requests', lambda *_args: [pgo.Request('example', [])])
    with pytest.raises(ValueError):
        pgo.exercise(Path('rr'), Fixture(local_root='.', examples=[]), Path('index'), {})
