import gzip
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import override
from unittest.mock import patch

from benchmarks.common.data import read_json
from benchmarks.public import repoqa

BODY = 'fn test() {\n  \n\treturn 42  \n}\n'
FILES = {'src/a': '// π\n' + BODY + BODY, 'src/b': BODY, 'lead': 'prefix\n'}
TASK = repoqa.Task(id='task', language='rust', root='scope', query='find it', path='src/a', start=2, end=5)


def passage(path: str, start: int, end: int, content: str) -> repoqa.Passage:
    return repoqa.Passage(path=path, start=start, end=end, content=content)


FULL = passage('src/a', 2, 5, BODY)
LEAD = passage('lead', 1, 1, 'prefix')


def evaluate(*results: object, prefix: int = 1, status: str = 'complete') -> repoqa.Score:
    # A controlled cost per line makes both boundaries exact without a vocabulary.
    return repoqa.score_task(
        TASK,
        Path('/scope'),
        FILES,
        {'status': status, 'results': list(results)},
        lambda line: prefix if line == 'prefix\n' else 1,
    )


class CoverageTests(unittest.TestCase):
    def test_line_cost_uses_source_whitespace_and_real_terminators(self) -> None:
        text = 'a\r\n\r\n\tb  '
        task = repoqa.Task(id='id', language='go', root='root', query='locate', path='f', start=1, end=3)
        result = passage('f', 1, 3, 'a\n\n\tb  \n')
        charged = []

        def count(line: str) -> int:
            charged.append(line)
            return len(line)

        row = repoqa.score_task(task, Path('root'), {'f': text}, {'results': [result]}, count)
        self.assertEqual(charged, ['a\n', '\n', '\tb  '])
        self.assertEqual(row['hits']['8000']['tokens'], 7)

    def test_overlap_and_duplicate_files(self) -> None:
        partial = passage('./src/a', 2, 4, 'fn test() {\r\n  \r\n\treturn 42  ')
        ending = passage('/scope/src/a', 4, 5, '\treturn 42  \n}')
        row = evaluate(LEAD, LEAD, partial, ending, FULL)
        self.assertEqual(row['rank'], 2)
        self.assertEqual(row['hits']['8000'], {'tokens': 5, 'coverage': 1.0, 'half': True, 'full': True})

    def test_identical_text_elsewhere_and_missing_whitespace_line(self) -> None:
        wrong_file = passage('src/b', 1, 4, BODY)
        duplicate = passage('src/a', 6, 9, BODY)
        row = evaluate(wrong_file, duplicate)
        self.assertEqual(row['rank'], 2)
        self.assertEqual(row['hits']['8000']['coverage'], 0)
        start = passage('src/a', 2, 2, 'fn test() {')
        end = passage('src/a', 4, 5, '\treturn 42  \n}')
        hit = evaluate(start, end)['hits']['8000']
        self.assertEqual(hit, {'tokens': 3, 'coverage': 0.75, 'half': True, 'full': False})

    def test_exact_limits_half_and_first_line_that_does_not_fit(self) -> None:
        hits = evaluate(LEAD, FULL, prefix=1998)['hits']
        self.assertEqual(hits['2000'], {'tokens': 2000, 'coverage': 0.5, 'half': True, 'full': False})
        self.assertEqual(hits['8000'], {'tokens': 2002, 'coverage': 1, 'half': True, 'full': True})
        self.assertTrue(evaluate(LEAD, FULL, prefix=7996)['hits']['8000']['full'])
        self.assertEqual(evaluate(LEAD, FULL, prefix=7997)['hits']['8000']['coverage'], 0.75)
        overflow = evaluate(LEAD, FULL, prefix=8001)
        self.assertEqual(overflow['rank'], 2)
        self.assertEqual(overflow['hits']['8000']['tokens'], 0)
        self.assertIsNone(evaluate(*([LEAD] * 50 + [FULL]))['rank'])

    def test_reject_fabricated_or_unscoped_source_even_after_overflow(self) -> None:
        invalid: list[dict[str, object]] = [
            {'path': '../src/a'},
            {'path': '/elsewhere/src/a'},
            {'path': 'missing'},
            {'start': 0},
            {'end': 10},
            {'content': None},
            {'content': BODY.replace('\t', ' ')},
            {'content': BODY.rstrip('}\n')},
        ]
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                evaluate(LEAD, {**FULL, **changes}, prefix=8001)

    def test_aggregate_includes_errors_and_partial_searches(self) -> None:
        half = passage('src/a', 2, 3, 'fn test() {\n  ')
        rows = [evaluate(LEAD, FULL), evaluate(half, status='incomplete'), evaluate(FULL, status='error'), evaluate()]
        summary = repoqa.aggregate(rows)
        self.assertEqual(summary['n'], 4)
        self.assertEqual(summary['errors'], 1)
        self.assertEqual(summary['incomplete'], 1)
        self.assertEqual(summary['hit1'], 0.25)
        self.assertEqual(summary['hit5'], 0.5)
        self.assertEqual(summary['mrr10'], 0.375)
        self.assertEqual(summary['half2000'], 0.5)
        self.assertEqual(summary['full8000'], 0.25)


class ReleaseTests(unittest.TestCase):
    @override
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name) / 'cache'
        self.dataset = Path(tmp.name) / 'test.json.gz'
        query = '  Locate a value.\n'
        needle = {'path': 'src/a', 'start_line': 1, 'end_line': 5, 'description': query}
        repo = {'repo': 'toy/example', 'content': FILES, 'needles': [needle]}
        data = {'rust': [repo], 'go': [repo]}
        self.dataset.write_bytes(gzip.compress(json.dumps(data).encode()))
        self.order = ['go-toy__example-00', 'rust-toy__example-00']
        self.tasks = repoqa.prepare(self.dataset, self.cache, self.order)

    def test_gzip_order_coordinates_and_label_isolation(self) -> None:
        task = self.tasks[0]
        query = task['query']
        self.assertEqual((task['start'], task['end']), (2, 5))
        self.assertEqual(query, '  Locate a value.\n')
        self.assertEqual([t['id'] for t in self.tasks], self.order)
        self.assertEqual(self.tasks, repoqa.prepare(self.dataset, self.cache, self.order))
        request = repoqa.request(task, self.cache)
        self.assertEqual(set(request), {'id', 'root', 'query', 'language'})
        root = Path(request['root'])
        self.assertEqual({str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}, set(FILES))
        start = len('// π\n'.encode())
        coords = repoqa.Needle(path='src/a', description=query, start_byte=start, end_byte=start + len(BODY.encode()))
        self.assertEqual(repoqa.target_span(coords, FILES['src/a']), (2, 5))

    def test_score_reads_a_file_or_stdin_without_closing_stdin(self) -> None:
        prediction: repoqa.Prediction = {'id': self.order[1], 'results': [FULL]}
        source = self.cache.parent / 'results.jsonl'
        source.write_text(json.dumps(prediction) + '\n')
        expected = repoqa.score(self.cache, [prediction], len)
        for args in ([str(source)], ['-'], []):
            stdin = io.StringIO('' if args == [str(source)] else source.read_text())
            with (
                self.subTest(args=args),
                patch.object(sys, 'argv', ['repoqa', 'score', str(self.cache), *args]),
                patch.object(sys, 'stdin', stdin),
                patch.object(repoqa, 'token_counter', return_value=len),
                redirect_stdout(io.StringIO()) as out,
                redirect_stderr(io.StringIO()),
            ):
                repoqa.main()
                self.assertFalse(stdin.closed)
                self.assertEqual([json.loads(line) for line in out.getvalue().splitlines()], expected)

    def test_selection_and_missing_results(self) -> None:
        good: repoqa.Prediction = {'id': self.order[1], 'results': [FULL]}
        rows = repoqa.score(self.cache, [good], len)
        self.assertEqual([row['id'] for row in rows], self.order)
        self.assertEqual([row['status'] for row in rows], ['error', 'complete'])
        self.assertEqual(repoqa.aggregate(rows)['full8000'], 0.5)
        self.assertEqual(repoqa.score(self.cache, [good], len, ids=self.order[1:]), rows[1:])
        self.assertEqual(repoqa.score(self.cache, [good], len, languages=['go']), rows[:1])
        unknown: repoqa.Prediction = {'id': 'other', 'results': []}
        for bad in ([good, good], [unknown]):
            with self.assertRaises(ValueError):
                repoqa.score(self.cache, bad, len)
        selections: list[list[str]] = [[], ['other'], [self.order[0]] * 2]
        for bad_ids in selections:
            with self.assertRaises(ValueError):
                repoqa.select(self.tasks, ids=bad_ids)
        invalid = self.cache.parent / 'invalid.json'
        invalid.write_text('null')
        with self.assertRaises(ValueError):
            read_json(list[str], invalid)

    def test_changed_source_labels_pins_or_order_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            repoqa.prepare(self.dataset, self.cache, self.order[::-1])
        with self.assertRaises(ValueError):
            repoqa.prepare(self.dataset, self.cache, self.order, pins=repoqa.Pins(sources={}, queries={}))
        (self.cache / 'corpus' / self.tasks[0]['root'] / 'lead').write_text('altered')
        with self.assertRaisesRegex(ValueError, 'source snapshot'):
            repoqa.load_cache(self.cache)
        (self.cache / 'queries.json').write_text('[]')
        with self.assertRaisesRegex(ValueError, 'tasks'):
            repoqa.load_cache(self.cache)
