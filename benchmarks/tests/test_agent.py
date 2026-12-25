import json
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import pytest

from benchmarks.issues import agent
from benchmarks.issues.agent import Match, Other, parse_event, path_stream, replay, suggest

needs_rg = pytest.mark.skipif(shutil.which('rg') is None, reason='needs ripgrep')


def fake_run(stdout: bytes, calls: list[list[str]]) -> Callable[..., subprocess.CompletedProcess[bytes]]:
    def run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout)

    return run


def test_only_issue_reaches_the_selector(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(agent.subprocess, 'run', fake_run(b'["foo","bar"]', calls))
    assert suggest(Path('rr'), '--leading-flag', 10) == ['foo', 'bar']
    assert calls == [['rr', '--suggest', '--json', '-n3', '--', '--leading-flag']]


@pytest.mark.parametrize('bad', [b'["a","a"]', b'[null]', b'[""]', b'["a","b","c","d"]', b'[]'])
def test_invalid_suggestions_are_rejected(monkeypatch: pytest.MonkeyPatch, bad: bytes) -> None:
    monkeypatch.setattr(agent.subprocess, 'run', fake_run(bad, []))
    with pytest.raises(ValueError):
        suggest(Path('rr'), 'select terms', 10)


def test_events_are_told_apart_by_type() -> None:
    match = parse_event(b'{"type":"match","data":{"path":{"text":"./a"},"submatches":[{},{}],"line_number":1}}')
    assert isinstance(match, Match)
    assert (match.data.path.text, len(match.data.submatches)) == ('./a', 2)
    assert isinstance(parse_event(b'{"type":"summary","data":{"elapsed_total":{}}}'), Other)
    for bad in [b'{"type":"match","data":{}}', b'{"type":"unknown"}', b'{}']:
        with pytest.raises(ValueError, match='rg event'):
            parse_event(bad)


@needs_rg
@pytest.mark.parametrize(
    ('words', 'expected'),
    [([], set()), (['missing'], set()), (['abc()', '--no-ignore'], {'.a\nb', 'a b'})],
)
def test_nul_framing_and_union_match_json_on_unusual_names(
    tmp_path: Path, words: list[str], expected: set[str]
) -> None:
    (tmp_path / '.a\nb').write_text('--no-ignore\nabc()')
    (tmp_path / 'a b').write_text('abc() abc()')
    (tmp_path / '-x').write_text('abc\n')
    with tempfile.TemporaryFile() as stream:
        names, _ = path_stream(tmp_path, words, stream, 30)
        assert names == expected
        raw = stream.read()
        assert raw.endswith(b'\0') == bool(expected)
        assert raw.count(b'\0') == len(expected)
    with tempfile.TemporaryFile() as stream:
        assert names == set(replay(tmp_path, words, stream, 30)[0])


@needs_rg
def test_combines_independent_steps_without_shell_or_pattern_syntax(tmp_path: Path) -> None:
    (tmp_path / 'z').write_text('header\nabc()\n--no-ignore\ntail')
    (tmp_path / 'b').write_text('header\nabc() abc() abc()')
    (tmp_path / 'x').write_text('abc abc $(no)\n')
    with tempfile.TemporaryFile() as stream:
        names, seen, _ = replay(tmp_path, ['abc()', '--no-ignore', 'does_not_exist'], stream, 30)
        assert names == ['b', 'z']
        assert seen == [2, 2, 2]
        events = [json.loads(line) for line in stream]
    assert sum(e['type'] == 'summary' for e in events) == 3
    assert any(e['type'] == 'context' for e in events)


@needs_rg
def test_no_shell_expansion_or_empty_trace(tmp_path: Path) -> None:
    (tmp_path / 'sample.txt').write_text('just text')
    with tempfile.TemporaryFile() as stream:
        names, seen, _ = replay(tmp_path, ['$(echo)', '.*'], stream, 30)
        assert (names, seen) == ([], [0, 0])
        assert stream.read()
