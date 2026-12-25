import subprocess
from pathlib import Path

import pytest

from benchmarks.common.data import checksums
from benchmarks.issues.models import Row, Task
from benchmarks.issues.report import summarize
from benchmarks.issues.trajectories import DIGESTS, INSTANCE, Message, checked, probes, recorded_tasks
from benchmarks.tests.support import changed, issue_row


def action(command: str, role: str = 'assistant') -> Message:
    fence = chr(96) * 3
    return Message(role=role, content=f'example\n{fence}bash\n{command}\n{fence}')


def recorded(name: str, dataset: str = 'verified') -> Task:
    return Task(dataset=dataset, id=name, repo='owner/project', base='rev', issue='issue')


def test_missing_records_cannot_silently_shrink_the_sample() -> None:
    assert len(DIGESTS) == 500
    verified = [recorded(name) for name in DIGESTS]
    subset = verified[5::2]
    assert recorded_tasks([recorded('other', 'multi'), *subset]) == subset
    with pytest.raises(ValueError, match='missing trajectory'):
        recorded_tasks([*verified, recorded('extra')])


def test_rejects_invalid_and_duplicate_entries() -> None:
    digest = 'a' * 64
    name = 'owner__project-2'
    row = f'{digest}  {name}'
    assert checksums([row], INSTANCE) == {name: digest}
    for rows in [[row, row], [f'0 {name}'], [f'{digest} ../{name}']]:
        with pytest.raises(ValueError, match='invalid checksum manifest'):
            checksums(rows, INSTANCE)


def test_search_only_uses_the_initial_exploration_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    messages = [
        action('grep -r injected', 'user'),
        Message(content='no role'),
        action('ls'),
        action('nl -ba pkg/base | sed -n "1,30p"'),
        action('grep -rnw . --exclude-dir=tmp -e "class Sample"'),
        action('grep -in "class Sample" pkg/unrelated'),
        action('grep -n target path | head -10'),
        action('sed -i "s/target/new/" path'),
        action('grep new path'),
    ]

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError('a recorded command was executed')

    monkeypatch.setattr(subprocess, 'run', refuse)
    assert probes(messages) == ['class Sample', 'target']


@pytest.mark.parametrize(
    'command',
    [
        'echo hello',
        'grep x; grep y',
        'grep -n $(whoami) x',
        'cat >file',
        'grep regex.* src/code',
        'grep -e first -e second',
        'grep -f /dev/null path',
        'grep a path | rm x',
        'grep "unbalanced',
    ],
)
def test_excludes_complex_patterns_commands_and_paths(command: str) -> None:
    assert probes([action(command)]) == []


def test_keeps_at_most_three_terms() -> None:
    assert probes([action(f'grep -n term_{i} /path_{i}') for i in range(5)]) == ['term_0', 'term_1', 'term_2']


def test_rejects_unknown_or_damaged_traces_offline(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='unknown trajectory'):
        checked(tmp_path, '../other')
    name = next(iter(DIGESTS))
    (tmp_path / 'actions').mkdir()
    (tmp_path / 'actions' / (name + '.json')).write_text('{}')
    with pytest.raises(ValueError, match='hash'):
        checked(tmp_path, name)


def row(active: bool) -> Row:
    hits = ['a'] if active else []
    return changed(
        issue_row({'agent': hits, 'count': hits}),
        candidates=len(hits),
        candidate_hits=len(hits),
        rg_seconds=0,
        rerank_seconds=0,
        probes='recorded',
        candidate_counts=[1] if active else [],
    )


def test_no_search_counts_as_a_miss_and_coverage_is_separate() -> None:
    report = summarize({'a': row(True), 'b': row(False)})
    assert report.tasks_with_probes == 1
    assert report.candidate_funnel == [0.5] * 3
    assert report.queries['agent']['recall'] == 0.5
    assert report.given_probes is not None
    assert report.given_probes['agent']['recall'] == 1.0


@pytest.mark.parametrize(
    'invalid',
    [
        {'candidate_counts': []},
        {'candidate_counts': [2, 1]},
        {'candidate_counts': [-1, 1]},
        {'candidate_hits': 2},
        {'candidate_counts': [0, 0, 0, 1]},
        {'candidates': 0, 'candidate_counts': []},
    ],
)
def test_inconsistent_sessions_are_rejected(invalid: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        summarize({'a': changed(row(True), **invalid)})
