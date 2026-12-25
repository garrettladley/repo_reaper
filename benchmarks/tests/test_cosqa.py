import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import override

from benchmarks.common.data import decode
from benchmarks.public import cosqa


class CoSQATest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / 'out'
        self.a = 'def first():\r\n    return "\u03b1"\r\n'
        self.b = 'def last():\n    pass'
        self.mapping = self.write('map.txt', {self.b: 42, self.a: 0})
        self.questions: list[cosqa.JsonObject] = [
            {
                'idx': 'b',
                'doc': '  Get \u03b1?\n',
                'code': self.a,
                'retrieval_idx': 0,
                'label': 1,
                'code_tokens': 'unused',
            },
            {'idx': 'a', 'doc': 'Do nothing', 'code': self.b, 'retrieval_idx': 42},
        ]
        self.test = self.write('test.json', self.questions)

    def write(self, name: str, data: object) -> Path:
        path = self.root / name
        if path.suffix == '.jsonl':
            path.write_text(''.join(json.dumps(row) + '\n' for row in decode(list[object], data)))
        else:
            path.write_text(json.dumps(data))
        return path

    def prepare(self, manifest: Path | None = None, order: list[str] | None = None) -> cosqa.Receipt:
        return cosqa.prepare(self.mapping, self.test, self.output, manifest=manifest, order=order, split='sample')

    def test_raw_sources_and_questions_preserved_and_separate(self) -> None:
        splits: list[cosqa.Split] = ['dev', 'test']
        for split in splits:
            with self.assertRaisesRegex(ValueError, '6,267'):
                cosqa.prepare(self.mapping, self.test, self.output, split=split)
        self.assertFalse(self.output.exists())
        receipt = self.prepare()
        self.assertEqual((receipt['files'], receipt['queries']), (2, 2))
        self.assertFalse(receipt['matching_manifest'])
        files, queries, labels = cosqa.verify(self.output)
        self.assertEqual(list(files), ['000000.py', '000001.py'])
        self.assertEqual(list(queries), ['b', 'a'])
        self.assertEqual(
            cosqa.read(self.output / 'queries.jsonl'), [{'id': q['idx'], 'query': q['doc']} for q in self.questions]
        )
        corpus = self.output / 'corpus'
        self.assertEqual({p.name for p in corpus.iterdir()}, set(files))
        for row in self.questions:
            code = decode(str, row['code']).encode()
            name = labels[decode(str, row['idx'])]
            self.assertEqual((corpus / name).read_bytes(), code)
            self.assertEqual(files[name], {'sha256': hashlib.sha256(code).hexdigest()})
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_only_complete_permutations_are_valid(self) -> None:
        for order in (['a'], ['a', 'a'], ['a', 'other'], ['ab']):
            with self.assertRaisesRegex(ValueError, 'order'):
                self.prepare(order=order)
        self.prepare(order=['a', 'b'])
        _, queries, labels = cosqa.verify(self.output)
        self.assertEqual(list(queries), ['a', 'b'])
        self.assertEqual((self.output / 'corpus' / labels['a']).read_bytes(), self.b.encode())

    def test_jsonl_supplied_layout_and_shared_answer(self) -> None:
        self.mapping = self.write('code.jsonl', [{'id': 'x', 'code': self.a}, {'id': 0, 'code': self.b}])
        self.test = self.write(
            'test.jsonl',
            [{'id': 'q', 'query': 'a', 'code_id': '0'}, {'id': 'r', 'query': 'a', 'code_id': 0, 'code': self.b}],
        )
        original = {
            name: {'sha256': hashlib.sha256(code.encode()).hexdigest(), 'source': i}
            for i, (name, code) in enumerate([('one.py', self.b), ('two.py', self.a)])
        }
        receipt = self.prepare(manifest=self.write('names.json', original))
        self.assertEqual(
            receipt['manifest_sha256'], hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()
        )
        files, _, labels = cosqa.verify(self.output)
        self.assertEqual(files, original)
        self.assertEqual(labels, {'q': 'one.py', 'r': 'one.py'})

    def test_ambiguous_or_invalid_labels_and_sources(self) -> None:
        first = self.questions[0]
        invalid: list[list[cosqa.JsonObject]] = [
            [],
            [first, first],
            [{**first, 'label': 0}],
            [{**first, 'code_id': 42}],
            [{**first, 'query': 'changed'}],
            [{**first, 'id': 'changed'}],
            [{**first, 'retrieval_idx': 42}],
            [{**first, 'retrieval_idx': False}],
            [{**first, 'retrieval_idx': '0'}],
            [{**first, 'retrieval_idx': -1}],
            [{**first, 'code': self.a.rstrip()}],
            [{'id': 'x', 'query': '?', 'code_id': 1}],
            [{'id': 'x', 'query': '?'}],
            [{**first, 'doc': ''}],
        ]
        for rows in invalid:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                cosqa.prepare(self.mapping, self.write('bad.json', rows), self.output, split='sample')
            self.assertFalse(self.output.exists())
        maps: list[object] = [{self.a: 0, self.b: '0'}, [{'code': self.a, 'id': i} for i in range(2)]]
        for data in maps:
            with self.assertRaises(ValueError):
                cosqa.snippets(data)
        self.mapping.write_text('{"same": 0, "same": 1}')
        with self.assertRaisesRegex(ValueError, 'duplicate JSON'):
            self.prepare()

    def test_jsonl_diagnostics_and_release_checks(self) -> None:
        path = self.write('rows.jsonl', [{'id': 'a'}, None])
        with self.assertRaisesRegex(ValueError, r'rows.jsonl:2: expected a JSON object'):
            list(cosqa.jsonl(path))
        self.prepare()
        files, queries, labels = cosqa.verify(self.output)
        splits: list[cosqa.Split] = ['dev', 'test']
        for split in splits:
            with self.assertRaisesRegex(ValueError, 'unexpected'):
                cosqa.fingerprint(files, queries, labels, split)

    def test_bad_manifest_never_writes_sources(self) -> None:
        for name in ('../escape.py', '/x.py', 'd/x.py', '.config', 'absent.py'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.prepare(manifest=self.write('manifest.json', {name: {'sha256': 'f' * 64}}))
            self.assertFalse(self.output.exists())

    def test_distinct_file_ranks_failures_and_cutoffs(self) -> None:
        self.mapping = self.write('code.jsonl', [{'id': i, 'code': f'x = {i}'} for i in range(11)])
        ids = ['one', 'five', 'ten', 'eleven', 'miss', 'error', 'timeout']
        self.test = self.write('test.jsonl', [{'id': q, 'query': q, 'code_id': 0} for q in ids])
        self.prepare()
        files, _, labels = cosqa.verify(self.output)
        target = labels['one']
        others = sorted(set(files) - {target})
        absolute = str((self.output / 'corpus' / others[0]).resolve())
        repeated = ['./' + others[0], absolute] * 10
        predictions: list[cosqa.JsonObject] = [
            {'id': 'one', 'paths': [target]},
            {'id': 'five', 'paths': [*others[:4], target]},
            {'id': 'ten', 'paths': repeated + others[:9] + [target, target]},
            {'id': 'eleven', 'paths': [*others, target]},
            {'id': 'miss', 'paths': []},
            {'id': 'error', 'status': 'error'},
            {'id': 'timeout', 'status': 'timeout', 'paths': [target]},
        ]
        summary, rows = cosqa.score(self.output, reversed(predictions))
        self.assertEqual([row['id'] for row in rows], ids)
        self.assertEqual([row['rank'] for row in rows], [1, 5, 10, 11, None, None, None])
        self.assertEqual(
            summary,
            {
                'n': 7,
                'errors': 2,
                'statuses': {'complete': 5, 'error': 1, 'timeout': 1},
                'hit1': 1 / 7,
                'hit5': 2 / 7,
                'hit10': 3 / 7,
                'hit100': 4 / 7,
                'mrr10': 1.3 / 7,
            },
        )

    def test_predictions_must_cover_every_id_and_only_real_files(self) -> None:
        self.prepare()
        target = cosqa.verify(self.output)[2]['b']
        a: cosqa.JsonObject = {'id': 'a', 'paths': []}
        b: cosqa.JsonObject = {'id': 'b', 'paths': [target]}
        invalid: list[list[cosqa.JsonObject]] = [
            [a],
            [a, b, a],
            [a, b, {'id': 'z', 'paths': []}],
            [a, {**b, 'query': 'other'}],
            [a, {**b, 'query_sha256': 'f' * 64}],
            [a, {**b, 'status': 'typo'}],
            [a, {**b, 'paths': target}],
        ]
        for rows in invalid:
            with self.assertRaises(ValueError):
                cosqa.score(self.output, rows)
        for bad in ('missing.py', 'other/' + target, '../' + target, str(self.root / target)):
            with self.subTest(path=bad), self.assertRaises(ValueError):
                cosqa.score(self.output, [a, {**b, 'paths': [target, bad]}])

    def test_verify_rejects_changed_inputs_and_symlinks(self) -> None:
        self.prepare()
        path = self.output / 'corpus' / '000000.py'
        for name in ('queries.jsonl', 'labels.json', 'manifest.json', 'receipt.json', path):
            file = self.output / name
            data = file.read_bytes()
            file.write_bytes(data.replace(b'Do nothing', b'Changed') if name == 'queries.jsonl' else b'{}')
            with self.assertRaises(ValueError):
                cosqa.verify(self.output)
            file.write_bytes(data)
        extra = self.output / 'corpus' / 'config.txt'
        extra.write_text('extra')
        with self.assertRaises(ValueError):
            cosqa.verify(self.output)
        extra.unlink()
        moved = path.rename(self.root / 'moved')
        path.symlink_to(moved)
        with self.assertRaises(ValueError):
            cosqa.verify(self.output)

    def test_latency_panel_selection_and_round_order(self) -> None:
        ids = [f'q{i}' for i in range(61)]
        chosen = cosqa.panel(reversed(ids))
        self.assertEqual(chosen[:4], ['q60', 'q38', 'q18', 'q7'])
        self.assertEqual(set(ids) - set(chosen), {'q22'})
        for repeat, start in [(-1, 'q50'), (0, 'q32'), (5, 'q28')]:
            ordered = cosqa.panel(ids, repeat)
            self.assertEqual(ordered[0], start)
            self.assertCountEqual(ordered, chosen)
        with self.assertRaises(ValueError):
            cosqa.panel(ids, 6)
