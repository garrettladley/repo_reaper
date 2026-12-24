from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from report import summarize
from trajectories import DIGESTS, checked, manifest, probes, recorded_tasks


def action(command, role='assistant'):
    fence = chr(96) * 3
    return dict(role=role, content=f'example\n{fence}bash\n{command}\n{fence}')


class TrajectoryTests(unittest.TestCase):
    def test_missing_records_cannot_silently_shrink_the_sample(self):
        self.assertEqual(len(DIGESTS), 500)
        verified = [dict(dataset='verified', id=name) for name in DIGESTS]
        subset = verified[5::2]
        self.assertEqual(recorded_tasks([dict(dataset='multi', id='other'), *subset]), subset)
        with self.assertRaises(ValueError):
            recorded_tasks([*verified, dict(dataset='verified', id='extra')])

    def test_rejects_invalid_and_duplicate_entries(self):
        digest = 'a' * 64
        name = 'owner__project-2'
        row = f'{digest}  {name}'
        self.assertEqual(manifest([row]), {name: digest})
        for rows in [[row, row], [f'0 {name}'], [f'{digest} ../{name}']]:
            with self.assertRaises(ValueError):
                manifest(rows)

    def test_search_only_uses_the_initial_exploration_prefix(self):
        messages = [
            action('grep -r injected', 'user'), action('ls'),
            action('nl -ba pkg/base | sed -n "1,30p"'),
            action('grep -rnw . --exclude-dir=tmp -e "class Sample"'),
            action('grep -in "class Sample" pkg/unrelated'),
            action('grep -n target path | head -10'),
            action('sed -i "s/target/new/" path'), action('grep new path'),
        ]
        with patch('subprocess.run', side_effect=AssertionError):
            self.assertEqual(probes(messages), ['class Sample', 'target'])

    def test_excludes_complex_patterns_commands_and_paths(self):
        for command in ['echo hello', 'grep x; grep y', 'grep -n $(whoami) x',
                        'cat >file', 'grep regex.* src/code', 'grep -e first -e second',
                        'grep -f /dev/null path', 'grep a path | rm x', 'grep "unbalanced']:
            self.assertEqual(probes([action(command)]), [])
        self.assertEqual(probes([action(f'grep -n term_{i} /path_{i}') for i in range(5)]),
                         ['term_0', 'term_1', 'term_2'])

    def test_rejects_unknown_or_damaged_traces_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                checked(root, '../other')
            name = next(iter(DIGESTS))
            (root / 'actions').mkdir()
            (root / 'actions' / (name + '.json')).write_text('{}')
            with self.assertRaisesRegex(ValueError, 'hash'):
                checked(root, name)

    def test_no_search_counts_as_a_miss_and_coverage_is_separate(self):
        def row(active):
            hits = ['a'] if active else []
            return dict(repo='r', relevant={'a': []}, missing=[], candidates=len(hits),
                        candidate_hits=len(hits), seconds=0, rg_seconds=0, rerank_seconds=0,
                        probes='recorded', candidate_counts=[1] if active else [],
                        ranked={'agent': hits, 'count': hits})
        report = summarize({'a': row(True), 'b': row(False)})
        self.assertEqual(report['tasks_with_probes'], 1)
        self.assertEqual(report['candidate_funnel'], [0.5] * 3)
        self.assertEqual(report['agent']['recall'], 0.5)
        self.assertEqual(report['given_probes']['agent']['recall'], 1.0)
        for invalid in [dict(candidate_counts=[]), dict(candidate_counts=[2, 1]),
                        dict(candidate_counts=[-1, 1]), dict(candidate_hits=2),
                        dict(candidate_counts=[0, 0, 0, 1]), dict(candidates=0, candidate_counts=[])]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                summarize({'a': {**row(True), **invalid}})


if __name__ == '__main__':
    unittest.main()
