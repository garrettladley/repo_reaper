import json
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.common.data import decode
from benchmarks.generated.fixture import Example, Fixture
from benchmarks.timing import pgo


class ProfileTest(unittest.TestCase):
    def test_training_queries_are_label_independent(self) -> None:
        choices = [Example(query=f'where is find_key_value_{i} defined', query_shape='identifier') for i in range(16)]
        fixture = Fixture(examples=choices, local_root='src')
        with patch('benchmarks.timing.pgo.subprocess.check_output', return_value=b'probe'):
            rows = list(pgo.requests(fixture, Path('index')))
            labeled: list[dict[str, object]] = [{**row, 'relevant': ['other']} for row in choices]
            relabeled = decode(Fixture, {'examples': labeled, 'local_root': 'src'})
            self.assertEqual(rows, list(pgo.requests(relabeled, Path('index'))))
        self.assertNotEqual(pgo.TRAIN_SEED, pgo.CHECK_SEED)
        self.assertEqual(len({r[0] for r in rows}), 13)
        for name, args, data, count in rows:
            if '--batch' in args:
                requests = list(map(json.loads, data.splitlines()))
                self.assertEqual(count, len(requests))
                self.assertEqual(count, 12 if name == 'frozen' else len(choices))

    def test_comparison_checks_all_equivalent_paths(self) -> None:
        replies = dict(
            identifier=['a'],
            build=['a'],
            validate=['a'],
            ranked=['a', 'b', 'c'],
            frozen=['a', 'b'],
            regex=['d'],
            **{'regex-batch': ['d', 'e']},
        )
        pgo.validate(replies)
        for name, hashes in replies.items():
            changed = hashes.copy()
            changed[-1 if name == 'frozen' else 0] = 'x'
            with self.subTest(name=name), self.assertRaises(ValueError):
                pgo.validate({**replies, name: changed})

    def test_empty_missing_or_wrong_response_is_rejected(self) -> None:
        for stdout in (b'', b'[]', b'{}', b'[0]\n[0]', b'malformed'):
            result = subprocess.CompletedProcess([], 0, stdout)
            with (
                patch('benchmarks.timing.pgo.subprocess.run', return_value=result),
                patch('benchmarks.timing.pgo.requests', return_value=[pgo.Request('example', [])]),
                self.subTest(stdout=stdout),
                self.assertRaises(ValueError),
            ):
                pgo.exercise(Path('rr'), Fixture(local_root='.', examples=[]), Path('index'), {})
