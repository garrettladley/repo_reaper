import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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


class TrajectoryTests(unittest.TestCase):
    def test_missing_records_cannot_silently_shrink_the_sample(self) -> None:
        self.assertEqual(len(DIGESTS), 500)
        verified = [recorded(name) for name in DIGESTS]
        subset = verified[5::2]
        self.assertEqual(recorded_tasks([recorded('other', 'multi'), *subset]), subset)
        with self.assertRaises(ValueError):
            recorded_tasks([*verified, recorded('extra')])

    def test_rejects_invalid_and_duplicate_entries(self) -> None:
        digest = 'a' * 64
        name = 'owner__project-2'
        row = f'{digest}  {name}'
        self.assertEqual(checksums([row], INSTANCE), {name: digest})
        for rows in [[row, row], [f'0 {name}'], [f'{digest} ../{name}']]:
            with self.assertRaises(ValueError):
                checksums(rows, INSTANCE)

    def test_search_only_uses_the_initial_exploration_prefix(self) -> None:
        messages = [
            action('grep -r injected', 'user'),
            action('ls'),
            action('nl -ba pkg/base | sed -n "1,30p"'),
            action('grep -rnw . --exclude-dir=tmp -e "class Sample"'),
            action('grep -in "class Sample" pkg/unrelated'),
            action('grep -n target path | head -10'),
            action('sed -i "s/target/new/" path'),
            action('grep new path'),
        ]
        with patch('subprocess.run', side_effect=AssertionError):
            self.assertEqual(probes(messages), ['class Sample', 'target'])

    def test_excludes_complex_patterns_commands_and_paths(self) -> None:
        for command in [
            'echo hello',
            'grep x; grep y',
            'grep -n $(whoami) x',
            'cat >file',
            'grep regex.* src/code',
            'grep -e first -e second',
            'grep -f /dev/null path',
            'grep a path | rm x',
            'grep "unbalanced',
        ]:
            self.assertEqual(probes([action(command)]), [])
        self.assertEqual(
            probes([action(f'grep -n term_{i} /path_{i}') for i in range(5)]), ['term_0', 'term_1', 'term_2']
        )

    def test_rejects_unknown_or_damaged_traces_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                checked(root, '../other')
            name = next(iter(DIGESTS))
            (root / 'actions').mkdir()
            (root / 'actions' / (name + '.json')).write_text('{}')
            with self.assertRaisesRegex(ValueError, 'hash'):
                checked(root, name)

    def test_no_search_counts_as_a_miss_and_coverage_is_separate(self) -> None:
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

        report = summarize({'a': row(True), 'b': row(False)})
        self.assertEqual(report['tasks_with_probes'], 1)
        self.assertEqual(report['candidate_funnel'], [0.5] * 3)
        self.assertEqual(report['queries']['agent']['recall'], 0.5)
        self.assertEqual(report['given_probes']['agent']['recall'], 1.0)
        changes: list[dict[str, object]] = [
            {'candidate_counts': []},
            {'candidate_counts': [2, 1]},
            {'candidate_counts': [-1, 1]},
            {'candidate_hits': 2},
            {'candidate_counts': [0, 0, 0, 1]},
            {'candidates': 0, 'candidate_counts': []},
        ]
        for invalid in changes:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                summarize({'a': changed(row(True), **invalid)})
