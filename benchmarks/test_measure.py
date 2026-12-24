import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import latency
import measure


class LatencyTest(unittest.TestCase):
    def test_pipes_flush_in_order_and_reject_wrong_responses(self):
        script = "import sys\nfor line in sys.stdin: print(line.strip(), flush=True)"
        responses = [latency.reference([sys.executable, '-c', f'print("[{n}]")'])
                     for n in [1, 2]]
        payload = [b'[1]\n', b'[2]\n']
        command = [sys.executable, '-c', script]
        intervals = latency.session(command, payload, responses)
        self.assertEqual(len(intervals), 2)
        with self.assertRaisesRegex(ValueError, 'response 1'):
            latency.session(command, payload[::-1], responses)

    def test_generated_regex_workload_needs_no_fix_or_labels(self):
        items = [{'query_shape': 'identifier', 'query': f'where is read_log_event_{n} defined'}
                 for n in range(4)]
        for n, pattern in enumerate(latency.patterns(items)):
            self.assertRegex(f'read_log_event_{n}', pattern)


@unittest.skipUnless(hasattr(os, 'wait4'), 'needs per-child resource usage')
class MeasurementTest(unittest.TestCase):
    def test_first_byte_timing_drains_the_pipe_and_rejects_empty_output(self):
        row = measure.run([sys.executable, '-c', 'print("x" * (1 << 20))'], first_byte=True)
        self.assertTrue(0 < row['first_ms'] <= row['ms'])
        with self.assertRaisesRegex(ValueError, 'no stdout'):
            measure.run([sys.executable, '-c', 'pass'], first_byte=True)

    def test_each_process_reads_the_entire_stream(self):
        command = [sys.executable, '-c', 'import sys; sys.exit(sys.stdin.read() != "sample")']
        with tempfile.TemporaryFile() as stream:
            stream.write(b'sample')
            stream.flush()
            results = measure.interleave([command, command], 2, stream.fileno())
        self.assertEqual([len(r['samples']) for r in results], [2, 2])
        self.assertEqual(set(results[0]['median']), {'cpu_ms', 'ms', 'rss_mib'})

    def test_alternates_order_and_preserves_binary_labels(self):
        with patch('measure.run', side_effect=[{'ms': m} for m in (1, 7, 9, 3)]) as run:
            results = measure.interleave(['a', 'b'], 2)
            self.assertEqual([call.args[0] for call in run.call_args_list], list('abba'))
            self.assertEqual([r['median']['ms'] for r in results], [2, 8])
        with self.assertRaises(ValueError):
            measure.interleave(['a'], 0)
