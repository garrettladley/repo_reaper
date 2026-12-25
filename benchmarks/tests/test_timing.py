import os
import re
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from benchmarks.common import process
from benchmarks.common.data import dumps, parse_json, sha256
from benchmarks.common.process import Command, Measurement, Sample, interleave, run
from benchmarks.generated import mix
from benchmarks.generated.fixture import Example, patterns
from benchmarks.issues.corpus import CORPUS_POLICY, task_dir
from benchmarks.issues.runs import SizedTree, representatives
from benchmarks.issues.sampling import split
from benchmarks.tests.support import changed, issue_row
from benchmarks.timing import (
    cache,
    command,
    edits,
    excerpts,
    latency,
    pgo,
    regex,
    regex_batch,
    repeat,
    replay,
    repos,
    stress,
)

runner = CliRunner()


def constant(n: float) -> Measurement:
    return Measurement(samples=[], median={'ms': n, 'cpu_ms': n, 'rss_mib': n})


def test_mixed_source_manifest_contains_only_checked_development_roots(tmp_path: Path) -> None:
    repo = next(f'org/{i}' for i in range(50) if split(f'org/{i}') == 'dev')
    row = changed(
        issue_row({'issue': ['src/lib.rs']}, repo),
        split='dev',
        mode='run',
        corpus_policy=CORPUS_POLICY,
        checked_count=True,
        base='1' * 40,
        files=5,
        bytes=16,
        relevant={'hidden.rs': []},
    )
    path = tmp_path / 'run.jsonl'
    (task_dir(path.parent, row) / 'tree').mkdir(parents=True)
    path.write_text(dumps(row))
    (result,) = mix.sources([path])
    assert set(result.dump()) == {'root', 'base', 'name', 'files', 'bytes'}
    changes: list[dict[str, object]] = [{'split': 'test'}, {'checked_count': False}, {'mode': 'agent'}]
    for change in changes:
        path.write_text(dumps(row.dump() | change))
        with pytest.raises(ValueError):
            list(mix.sources([path]))
    other = next(f'org/{i}' for i in range(50) if split(f'org/{i}') == 'test')
    path.write_text(dumps(row.dump() | {'split': 'test', 'repo': other}))
    with pytest.raises(ValueError):
        list(mix.sources([path]))
    assert next(mix.sources([path], 'test')).name == other
    path.write_text(dumps(row.dump() | {'split': 'test'}))
    with pytest.raises(ValueError):
        list(mix.sources([path], 'test'))


def test_representatives_ignore_ranks_and_use_deterministic_ties() -> None:
    rows = [
        SizedTree(repo=repo, id=ident, bytes=size)
        for repo, ident, size in [('b', 'm', 5), ('a', 'c', 100), ('a', 'y', 10), ('a', 'a', 10), ('b', 'z', 4)]
    ]
    for order in (rows, rows[::-1]):
        assert [r.id for r in representatives(order)] == ['y', 'm']


def test_ratios_give_each_repository_one_vote() -> None:
    def sample(repo: str, baseline: float, candidate: float) -> repos.Comparison:
        return repos.Comparison(
            repo=repo,
            baseline=repos.SearchResult(output_sha256='', **constant(baseline).dump()),
            candidate=repos.SearchResult(output_sha256='', **constant(candidate).dump()),
        )

    samples = [sample('a', 900, 300), sample('b', 1, 3)]
    timing = repos.ratios(samples)['ms']
    assert timing.candidate_over_baseline == pytest.approx(1)
    assert (timing.worst_repo, timing.faster_or_smaller) == ('b', 1)
    with pytest.raises(ValueError):
        repos.ratios(samples + samples)


def test_measurement_uses_child_environment_without_mutating_parent(tmp_path: Path) -> None:
    # Some interpreters write bytecode caches under HOME.
    home = str(tmp_path)
    check = 'import os,sys; sys.exit(os.environ["HOME"] != sys.argv[1])'
    before = os.environ.get('HOME')
    interleave([[sys.executable, '-c', check, home]], 1, env={**os.environ, 'HOME': home})
    assert os.environ.get('HOME') == before


def test_warm_snapshot_is_unchanged_and_outputs_are_identical(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def response(argv: Command) -> bytes:
        if '--reindex' in argv:
            snapshot = Path(argv[argv.index('--index-dir') + 1]) / 'ranked.rr'
            snapshot.parent.mkdir(exist_ok=True)
            snapshot.write_bytes(b'content')
        return b'[]'

    def untimed(commands: Sequence[Command], _runs: int) -> list[Measurement]:
        return [constant(0) for _ in commands]

    calls: list[Sequence[Command]] = []
    timer: list[Callable[[Sequence[Command], int], list[Measurement]]] = [untimed]

    def interleaved(commands: Sequence[Command], runs: int) -> list[Measurement]:
        calls.append(commands)
        return timer[0](commands, runs)

    monkeypatch.setattr(cache.subprocess, 'check_output', response)
    monkeypatch.setattr(cache, 'interleave', interleaved)

    def measure(frozen: bool = False) -> list[cache.CacheRow]:
        return list(cache.measure(['a', 'b'], Path('root'), '-x', 3, tmp_path, frozen))

    rows = measure()
    assert [(r.binary, r.mode, r.disk_bytes) for r in rows] == [
        ('a', 'rebuild', 7),
        ('b', 'rebuild', 7),
        ('a', 'warm', 7),
        ('b', 'warm', 7),
    ]
    assert parse_json(dict[str, object], dumps(rows[0])) == {
        'binary': 'a',
        'directory': 'root',
        'query': '-x',
        'mode': 'rebuild',
        'disk_bytes': 7,
        'output_sha256': sha256(b'[]'),
        'samples': [],
        'median': {'ms': 0.0, 'cpu_ms': 0.0, 'rss_mib': 0.0},
    }
    warm = calls[-1]
    assert warm[0][2] != warm[1][2]
    assert warm[0][-2:] == ['--', '-x']

    assert [row.mode for row in measure(frozen=True)] == ['rebuild'] * 2 + ['warm'] * 2 + ['frozen'] * 2
    reads = calls[-1]
    assert reads[2] == ['a', '--frozen-index', *reads[0][1:]]
    assert reads[3] == ['b', '--frozen-index', *reads[1][1:]]

    def corrupt(commands: Sequence[Command], runs: int) -> list[Measurement]:
        if '--reindex' not in commands[0]:
            (tmp_path / '1' / 'ranked.rr').write_bytes(b'changed size')
        return untimed(commands, runs)

    timer[0] = corrupt
    with pytest.raises(ValueError, match='rewrote'):
        measure()

    outputs = iter([b'[]', b'[1]'])
    monkeypatch.setattr(cache.subprocess, 'check_output', lambda _argv: next(outputs))
    with pytest.raises(ValueError, match='ranked output'):
        list(cache.measure(['a'], Path('root'), 'x', 1, Path('unused')))


def test_pipes_flush_in_order_and_reject_wrong_responses() -> None:
    script = 'import sys\nfor line in sys.stdin: print(line.strip(), flush=True)'
    responses = [latency.reference([sys.executable, '-c', f'print("[{n}]")']) for n in [1, 2]]
    payload = [b'[1]\n', b'[2]\n']
    echo = [sys.executable, '-c', script]
    assert len(latency.session(echo, payload, responses)) == 2
    with pytest.raises(ValueError, match='response 1'):
        latency.session(echo, payload[::-1], responses)


def test_generated_regex_workload_needs_no_fix_or_labels() -> None:
    items = [Example(query_shape='identifier', query=f'where is read_log_event_{n} defined') for n in range(4)]
    for n, pattern in enumerate(patterns(items)):
        assert re.search(pattern, f'read_log_event_{n}')


needs_wait4 = pytest.mark.skipif(not hasattr(os, 'wait4'), reason='needs per-child resource usage')


@needs_wait4
def test_first_byte_timing_drains_the_pipe_and_rejects_empty_output() -> None:
    row = run([sys.executable, '-c', 'print("x" * (1 << 20))'], first_byte=True)
    assert 0 < row['first_ms'] <= row['ms']
    with pytest.raises(ValueError, match='no stdout'):
        run([sys.executable, '-c', 'pass'], first_byte=True)


@needs_wait4
def test_each_process_reads_the_entire_stream(tmp_path: Path) -> None:
    check = [sys.executable, '-c', 'import sys; sys.exit(sys.stdin.read() != "sample")']
    with (tmp_path / 'stream').open('w+b') as stream:
        stream.write(b'sample')
        stream.flush()
        results = interleave([check, check], 2, stream.fileno())
    assert [len(r.samples) for r in results] == [2, 2]
    assert set(results[0].median) == {'cpu_ms', 'ms', 'rss_mib'}


@needs_wait4
def test_cli_rewinds_before_each_warmup_and_sample(tmp_path: Path) -> None:
    source = tmp_path / 'stream'
    source.write_bytes(b'payload')
    argv = [
        '--runs',
        '1',
        '--input',
        str(source),
        '--baseline',
        sys.executable,
        sys.executable,
        '-c',
        'import sys; sys.exit(sys.stdin.buffer.read() != b"payload")',
    ]
    result = runner.invoke(command.app, argv)
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert len(lines) == 2
    first = parse_json(dict[str, object], lines[0])
    assert list(first) == ['command', 'samples', 'median']
    assert first['command'] == [sys.executable, '-c', argv[-1]]


def fake_interleave(calls: list[tuple[list[Command], int, bool, bool]]) -> Callable[..., list[Measurement]]:
    def timed(
        commands: list[Command], runs: int, input_fd: int | None = None, first_byte: bool = False
    ) -> list[Measurement]:
        calls.append((commands, runs, input_fd is not None, first_byte))
        return [constant(1) for _ in commands]

    return timed


def test_cli_passes_the_timed_command_options_through(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[list[Command], int, bool, bool]] = []
    monkeypatch.setattr(command, 'interleave', fake_interleave(calls))
    timed = ['rr', '-n', '3', 'foo', '--runs', '9', '-h', '--input', 'x', '--', 'y']
    result = runner.invoke(command.app, ['--runs', '3', '--baseline', 'old', '--first-byte', *timed])
    assert result.exit_code == 0, result.output
    expected = [['old', *timed[1:]], timed]
    assert calls == [(expected, 1, False, True), (expected, 3, False, True)]
    rows = [parse_json(dict[str, object], line) for line in result.stdout.splitlines()]
    assert [row['command'] for row in rows] == expected
    assert rows[0] == {'command': expected[0], 'samples': [], 'median': {'ms': 1.0, 'cpu_ms': 1.0, 'rss_mib': 1.0}}

    calls.clear()
    result = runner.invoke(command.app, ['rr', '--json'])
    assert result.exit_code == 0, result.output
    assert calls[-1] == ([['rr', '--json']], 7, False, False)


@pytest.mark.parametrize('argv', [[], ['--bogus', 'rr'], ['--runs', '0', 'rr']])
def test_cli_usage_errors(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    calls: list[tuple[list[Command], int, bool, bool]] = []
    monkeypatch.setattr(command, 'interleave', fake_interleave(calls))
    assert runner.invoke(command.app, argv).exit_code == 2
    assert not calls


def test_alternates_order_and_preserves_binary_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    timed: list[Command] = []
    samples: Iterator[Sample] = iter({'ms': m} for m in (1.0, 7.0, 9.0, 3.0))

    def fake(argv: Command, *_args: object, **_kwargs: object) -> Sample:
        timed.append(argv)
        return next(samples)

    monkeypatch.setattr(process, 'run', fake)
    results = interleave([['a'], ['b']], 2)
    assert timed == [['a'], ['b'], ['b'], ['a']]
    assert [r.median['ms'] for r in results] == [2, 8]
    with pytest.raises(ValueError):
        interleave([['a']], 0)


APPS: list[typer.Typer] = [
    cache.app,
    command.app,
    edits.app,
    excerpts.app,
    latency.app,
    pgo.app,
    regex.app,
    regex_batch.app,
    repeat.app,
    replay.app,
    repos.app,
    stress.app,
]


@pytest.mark.parametrize('app', APPS)
def test_help_exits_cleanly(app: typer.Typer) -> None:
    result = runner.invoke(app, ['-h'])
    assert result.exit_code == 0, result.output
    assert 'Usage' in result.stdout


@pytest.mark.parametrize(
    ('app', 'argv'),
    [
        (latency.app, ['a', 'b']),
        (latency.app, ['--evaluation', 'e.json', '--directory', '.', 'a', 'b']),
        (latency.app, ['--directory', '.', '--regex', '--files', 'a', 'b']),
        (latency.app, ['--directory', '.', '--count', '0', 'a', 'b']),
        (latency.app, ['--directory', '.', 'a']),
        (regex_batch.app, ['eval.json', '--count', '1', '--patterns', 'p.jsonl']),
        (regex_batch.app, ['eval.json', '--runs', '0']),
        (edits.app, ['--scale', 'huge']),
        (replay.app, []),
        (repos.app, ['run.jsonl']),
        (stress.app, ['binaries', 'unused', '--implicit-offsets']),
        (stress.app, ['other', 'unused']),
        (pgo.app, ['work', '--scale', 'xl']),
    ],
)
def test_usage_errors_exit_2(app: typer.Typer, argv: list[str]) -> None:
    result = runner.invoke(app, argv)
    assert result.exit_code == 2, result.output
