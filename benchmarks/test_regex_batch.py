import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import measure_regex_batch as batch


class RegexBatchTest(unittest.TestCase):
    def test_order_quoting_and_metacharacters(self):
        examples = [dict(query_shape='identifier', query='ID$0'),
                    dict(query_shape='navigational', query='"a.(β)* | [c]\\?+"')]
        lines = batch.payload(examples, 2).splitlines()
        self.assertEqual([json.loads(line) for line in lines],
                         [r'ID\$0', r'a\.\(β\)\* \| \[c\]\\\?\+'])
        for count in [0, 3]:
            with self.assertRaises(ValueError):
                batch.payload(examples, count)
        with self.assertRaises(ValueError):
            batch.pattern(dict(query_shape='navigational', query='invalid'))

    def test_counts_misses_and_checks_output_before_timing(self):
        with tempfile.TemporaryFile() as source:
            source.write(b'[]\n[{},{}]\n')
            summary = batch.warmup(['cat'], source, 2)
            self.assertEqual((summary['hits'], summary['nonempty']), (2, 1))
            with self.assertRaises(RuntimeError):
                batch.warmup(['cat'], source, 3)
        with patch.object(batch, 'warmup', side_effect=[summary, {**summary, 'output_hash': 'x'}]):
            with self.assertRaisesRegex(ValueError, 'changed regex output'):
                batch.benchmark(Path('.'), b'"foo"\n', ['a', 'b'], 1)
