import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import build_pgo


class ProfileTest(unittest.TestCase):
    def test_training_queries_are_label_independent(self):
        choices = [dict(query=f'where is find_key_value_{i} defined', query_shape='identifier')
                   for i in range(16)]
        fixture = dict(examples=choices, local_root='src')
        with patch('build_pgo.subprocess.check_output', return_value=b'probe'):
            rows = list(build_pgo.requests(fixture, 'index'))
            for row in choices:
                row['relevant'] = ['other']
            self.assertEqual(rows, list(build_pgo.requests(fixture, 'index')))
        self.assertNotEqual(build_pgo.TRAIN_SEED, build_pgo.CHECK_SEED)
        self.assertEqual(len({r[0] for r in rows}), 13)
        for name, args, data, count in rows:
            if '--batch' in args:
                requests = list(map(json.loads, data.splitlines()))
                self.assertEqual(count, len(requests))
                self.assertEqual(count, 12 if name == 'frozen' else len(choices))

    def test_comparison_checks_all_equivalent_paths(self):
        replies = dict(identifier=['a'], build=['a'], validate=['a'], ranked=['a', 'b', 'c'],
                       frozen=['a', 'b'], regex=['d'], **{'regex-batch': ['d', 'e']})
        build_pgo.validate(replies)
        for name, hashes in replies.items():
            changed = hashes.copy()
            changed[-1 if name == 'frozen' else 0] = 'x'
            with self.subTest(name=name), self.assertRaises(ValueError):
                build_pgo.validate({**replies, name: changed})

    def test_empty_missing_or_wrong_response_is_rejected(self):
        for stdout in (b'', b'[]', b'{}', b'[0]\n[0]', b'malformed'):
            result = subprocess.CompletedProcess([], 0, stdout)
            with patch('build_pgo.subprocess.run', return_value=result), \
                    patch('build_pgo.requests', return_value=[('example', [], b'', 1)]), \
                    self.subTest(stdout=stdout), self.assertRaises(ValueError):
                build_pgo.exercise(Path('rr'), dict(local_root='.'), Path('index'), {})
