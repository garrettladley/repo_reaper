import unittest
from typing import override

from benchmarks.generated.mix_report import (
    Evaluation,
    LabeledExample,
    LabeledFile,
    Labels,
    Manifest,
    Project,
    RankedQuery,
    RankedRun,
    evaluate,
    labels,
    results,
)


class MixedReportTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        self.manifest = Manifest(
            files=3,
            bytes=13,
            queries=2,
            extensions={'zig': 2, 'kt': 1},
            seed=7,
            tree_blake3='example',
            projects=[Project(name='org/small', files=1), Project(name='org/big', files=2)],
        )
        self.a, self.b, self.c = 'org/small/A.kt', 'org/big/b.zig', 'org/big/c.ZIG'
        self.data = Labels(
            examples=[
                LabeledExample(
                    query=query,
                    query_shape=shape,
                    results=[LabeledFile(path=p, relevant=True, evidence=[{'start_line': 2}]) for p in gold],
                )
                for query, shape, gold in [
                    ('Foo', 'identifier', [self.a, self.b]),
                    ('"some text"', 'navigational', [self.c]),
                ]
            ]
        )
        self.bank, self.summary = labels(self.manifest, self.data)
        self.evaluation = Evaluation(
            corpus={'indexed_documents': 3, 'skipped_documents': 0, 'respect_gitignore': False},
            file_retrieval=RankedRun(
                k=2,
                queries=[
                    RankedQuery(query=q, query_shape=shape, relevant_docs=sorted(gold), retrieved_docs=[self.a, self.b])
                    for q, (shape, gold) in self.bank.items()
                ],
            ),
        )

    def test_each_project_and_each_query_get_separate_averages(self) -> None:
        ranked = results(self.evaluation, self.bank, self.summary['files'], 2)
        one = evaluate(self.bank, ranked, 1, {'foo'})
        self.assertEqual(self.summary['lines'], 3)
        self.assertEqual(self.summary['multi_target'], 1)
        self.assertEqual(one['queries']['all']['recall'], 0.25)
        self.assertEqual(one['queries']['seen']['recall'], 0.5)
        self.assertEqual(one['queries']['unseen']['recall'], 0)
        self.assertEqual(one['project_mean_file_recall'], 0.5)
        self.assertEqual(one['extensions']['zig']['labels'], 2)
        two = evaluate(self.bank, ranked, 2, None)
        self.assertEqual(two['project_mean_file_recall'], 0.75)
        self.assertEqual(two['queries']['all']['recall'], 0.5)

    def test_incomplete_or_incompatible_runs_are_rejected(self) -> None:
        rank = self.evaluation['file_retrieval']
        first, other = rank['queries']
        invalid: list[list[RankedQuery]] = [
            [first],
            [first, first],
            [first, {**other, 'relevant_docs': [self.b]}],
            [first, {**other, 'retrieved_docs': [self.b, self.b]}],
            [first, {**other, 'query_shape': 'identifier'}],
        ]
        for queries in invalid:
            changed = Evaluation(corpus=self.evaluation['corpus'], file_retrieval=RankedRun(k=2, queries=queries))
            with self.assertRaises(ValueError):
                results(changed, self.bank, self.summary['files'], 2)
        with self.assertRaises(ValueError):
            results(self.evaluation, self.bank, self.summary['files'], 3)
        self.evaluation['corpus']['skipped_documents'] = 1
        with self.assertRaises(ValueError):
            results(self.evaluation, self.bank, self.summary['files'], 1)

    def test_queries_and_labels_are_unique(self) -> None:
        first = self.data['examples'][0]
        with self.assertRaises(ValueError):
            labels(self.manifest, Labels(examples=[first, first]))
        first['results'].append(first['results'][0])
        with self.assertRaises(ValueError):
            labels(self.manifest, self.data)
