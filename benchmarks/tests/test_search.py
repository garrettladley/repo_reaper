import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.public import search
from benchmarks.timing import stress


class SearchTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_snippet_batches_keep_question_order_and_reject_short_output(self) -> None:
        questions = [dict(id='a', query='first'), dict(id='b', query='second')]
        (self.root / 'queries.jsonl').write_text(''.join(json.dumps(q) + '\n' for q in questions))
        rows = [[dict(path='x', score=1)], []]
        output = ''.join(json.dumps(row) + '\n' for row in rows).encode()
        with patch.object(subprocess, 'check_output', return_value=output) as run:
            self.assertEqual(list(search.cosqa(Path('rr'), self.root)),
                             [dict(id='a', paths=['x']), dict(id='b', paths=[])])
        self.assertEqual(run.call_args.kwargs['input'], b'"first"\n"second"\n')
        with patch.object(subprocess, 'check_output', return_value=b'[]\n'):
            with self.assertRaisesRegex(ValueError, 'one response per question'):
                list(search.cosqa(Path('rr'), self.root))

    def test_repository_searches_record_failures(self) -> None:
        questions = self.root / 'questions.jsonl'
        questions.write_text(''.join(json.dumps(dict(id=i, query='-q', root='tree')) + '\n' for i in 'abc'))
        replies = [subprocess.CompletedProcess([], code, out) for code, out in [(0, b'[{"path": "x"}]'), (1, b'[]'), (2, b'')]]
        with patch.object(subprocess, 'run', side_effect=replies) as run:
            rows = list(search.repoqa(Path('rr'), questions))
        self.assertEqual(rows, [dict(id='a', status='complete', results=[dict(path='x')]),
                                dict(id='b', status='complete', results=[]), dict(id='c', status='error')])
        self.assertEqual(run.call_args.args[0][-2:], ['--', '-q'])

    def test_stress_binaries_are_sparse_and_large(self) -> None:
        stress.binaries(self.root)
        self.assertEqual([(self.root / f'archive{i}').stat().st_size for i in range(4)], [64 << 20] * 4)
        self.assertEqual((self.root / 'visible.txt').read_text(), 'reschedule_service_process')


if __name__ == '__main__':
    unittest.main()
