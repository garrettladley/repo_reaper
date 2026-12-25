from collections.abc import Callable

import pytest

from benchmarks.generated.mix_report import (
    Bank,
    CorpusSummary,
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

Pick = Callable[[RankedQuery, RankedQuery], list[RankedQuery]]
A, B, C = 'org/small/A.kt', 'org/big/b.zig', 'org/big/c.ZIG'


def manifest() -> Manifest:
    return Manifest(
        files=3,
        bytes=13,
        queries=2,
        extensions={'zig': 2, 'kt': 1},
        seed=7,
        tree_blake3='example',
        projects=[Project(name='org/small', files=1), Project(name='org/big', files=2)],
    )


def data() -> Labels:
    return Labels(
        examples=[
            LabeledExample(
                query=query,
                query_shape=shape,
                results=[LabeledFile(path=p, relevant=True, evidence=[{'start_line': 2}]) for p in gold],
            )
            for query, shape, gold in [('Foo', 'identifier', [A, B]), ('"some text"', 'navigational', [C])]
        ]
    )


def evaluation(bank: Bank) -> Evaluation:
    return Evaluation(
        corpus={'indexed_documents': 3, 'skipped_documents': 0, 'respect_gitignore': False},
        file_retrieval=RankedRun(
            k=2,
            queries=[
                RankedQuery(query=q, query_shape=shape, relevant_docs=sorted(gold), retrieved_docs=[A, B])
                for q, (shape, gold) in bank.items()
            ],
        ),
    )


@pytest.fixture
def labeled() -> tuple[Bank, CorpusSummary]:
    return labels(manifest(), data())


def test_each_project_and_each_query_get_separate_averages(labeled: tuple[Bank, CorpusSummary]) -> None:
    bank, summary = labeled
    ranked = results(evaluation(bank), bank, summary.files, 2)
    one = evaluate(bank, ranked, 1, {'foo'})
    assert summary.lines == 3
    assert summary.multi_target == 1
    assert summary.dump()['shapes'] == {'identifier': 1, 'navigational': 1}
    assert one.queries['all']['recall'] == 0.25
    assert one.queries['seen']['recall'] == 0.5
    assert one.queries['unseen']['recall'] == 0
    assert one.project_mean_file_recall == 0.5
    assert one.extensions['zig'].labels == 2
    two = evaluate(bank, ranked, 2, None)
    assert two.project_mean_file_recall == 0.75
    assert two.queries['all']['recall'] == 0.5


def changed(query: RankedQuery, **update: object) -> RankedQuery:
    return query.model_copy(update=update)


@pytest.mark.parametrize(
    'pick',
    [
        lambda first, _: [first],
        lambda first, _: [first, first],
        lambda first, other: [first, changed(other, relevant_docs=[B])],
        lambda first, other: [first, changed(other, retrieved_docs=[B, B])],
        lambda first, other: [first, changed(other, query_shape='identifier')],
    ],
)
def test_incomplete_or_incompatible_runs_are_rejected(labeled: tuple[Bank, CorpusSummary], pick: Pick) -> None:
    bank, summary = labeled
    run = evaluation(bank)
    first, other = run.file_retrieval.queries
    edited = Evaluation(corpus=run.corpus, file_retrieval=RankedRun(k=2, queries=pick(first, other)))
    with pytest.raises(ValueError, match=r'mismatched|incomplete'):
        results(edited, bank, summary.files, 2)


def test_cutoff_and_coverage_must_match(labeled: tuple[Bank, CorpusSummary]) -> None:
    bank, summary = labeled
    run = evaluation(bank)
    with pytest.raises(ValueError, match='cutoff mismatch'):
        results(run, bank, summary.files, 3)
    run.corpus['skipped_documents'] = 1
    with pytest.raises(ValueError, match='cutoff mismatch'):
        results(run, bank, summary.files, 1)


def test_queries_and_labels_are_unique() -> None:
    labeled = data()
    first = labeled.examples[0]
    with pytest.raises(ValueError, match='duplicate query'):
        labels(manifest(), Labels(examples=[first, first]))
    first.results.append(first.results[0])
    with pytest.raises(ValueError, match='invalid labeled file'):
        labels(manifest(), labeled)
