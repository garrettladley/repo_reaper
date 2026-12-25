"""Audit a mixed-source fixture and score the same searches at several cutoffs."""

import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from collections.abc import Set as AbstractSet
from pathlib import Path, PurePosixPath
from typing import Annotated

import typer

from benchmarks.common.cli import command, emit
from benchmarks.common.data import Record, read_json
from benchmarks.common.metrics import Scores, means, metrics
from benchmarks.generated.fixture import Example, load_fixture

# Query shape and relevant paths for each distinct query.
Bank = dict[str, tuple[str, set[str]]]


class Project(Record):
    name: str
    files: int


class Manifest(Record):
    seed: int
    queries: int
    files: int
    bytes: int
    tree_blake3: str
    extensions: dict[str, int]
    projects: list[Project]


class LabeledFile(Record):
    path: str
    relevant: bool
    evidence: list[object]


class LabeledExample(Example):
    results: list[LabeledFile]


class Labels(Record):
    examples: list[LabeledExample]


class CorpusSummary(Record):
    projects: int
    extensions: int
    targets: int
    multi_target: int
    lines: int
    shapes: dict[str, int]
    seed: int
    queries: int
    files: int
    bytes: int
    tree_blake3: str


class RankedQuery(Example):
    relevant_docs: list[str]
    retrieved_docs: list[str]


class RankedRun(Record):
    k: int
    queries: list[RankedQuery]


class Evaluation(Record):
    corpus: dict[str, object]
    file_retrieval: RankedRun


class Group(Record):
    hits: int
    labels: int
    recall: float


class CutoffReport(Record):
    cutoff: int
    queries: dict[str, dict[str, int | float]]
    project_mean_file_recall: float
    projects: dict[str, Group]
    extensions: dict[str, Group]


def project_name(path: str) -> str:
    return '/'.join(path.split('/', 2)[:2])


def labels(manifest: Manifest, data: Labels) -> tuple[Bank, CorpusSummary]:
    projects = {row.name for row in manifest.projects}
    if len(projects) != len(manifest.projects) or sum(row.files for row in manifest.projects) != manifest.files:
        raise ValueError('invalid project inventory')
    bank: Bank = {}
    lines = 0
    for sample in data.examples:
        query = sample.query
        files: set[str] = set()
        for result in sample.results:
            name = result.path
            if (
                name in files
                or name.count('/') < 2
                or project_name(name) not in projects
                or not result.relevant
                or not result.evidence
            ):
                raise ValueError('invalid labeled file')
            files.add(name)
            lines += len(result.evidence)
        if not files or not query or query in bank:
            raise ValueError('empty or duplicate query or targets')
        bank[query] = (sample.query_shape, files)
    if not bank or len(bank) != manifest.queries:
        raise ValueError('incorrect query count')
    return bank, CorpusSummary(
        projects=len(projects),
        extensions=len(manifest.extensions),
        targets=sum(len(files) for _, files in bank.values()),
        multi_target=sum(len(files) > 1 for _, files in bank.values()),
        lines=lines,
        shapes=Counter(shape for shape, _ in bank.values()),
        seed=manifest.seed,
        queries=manifest.queries,
        files=manifest.files,
        bytes=manifest.bytes,
        tree_blake3=manifest.tree_blake3,
    )


def results(data: Evaluation, bank: Bank, files: int, k: int) -> dict[str, list[str]]:
    coverage = {'indexed_documents': files, 'skipped_documents': 0, 'respect_gitignore': False}
    run = data.file_retrieval
    if data.corpus != coverage or not 0 < k <= run.k:
        raise ValueError('corpus coverage or cutoff mismatch')
    ranked: dict[str, list[str]] = {}
    for item in run.queries:
        query, docs, relevant = item.query, item.retrieved_docs, item.relevant_docs
        if (
            query in ranked
            or bank.get(query) != (item.query_shape, set(relevant))
            or len(relevant) != len(set(relevant))
            or len(docs) > run.k
            or len(docs) != len(set(docs))
        ):
            raise ValueError('mismatched query, labels or ranking')
        ranked[query] = docs
    if ranked.keys() != bank.keys():
        raise ValueError('incomplete query set')
    return ranked


def grouped_hits(groups: Mapping[str, list[bool]]) -> dict[str, Group]:
    return {
        key: Group(hits=sum(found), labels=len(found), recall=sum(found) / len(found))
        for key, found in sorted(groups.items())
    }


def evaluate(bank: Bank, ranked: Mapping[str, list[str]], k: int, seen: AbstractSet[str] | None) -> CutoffReport:
    projects: defaultdict[str, list[bool]] = defaultdict(list)
    extensions: defaultdict[str, list[bool]] = defaultdict(list)
    slices: defaultdict[str, list[Scores]] = defaultdict(list)
    for query, (shape, files) in bank.items():
        docs = ranked[query]
        scores = metrics(docs, files, k)
        slices['all'].append(scores)
        slices[shape].append(scores)
        if seen is not None:
            slices['seen' if query.casefold() in seen else 'unseen'].append(scores)
        top = set(docs[:k])
        for path in files:
            projects[project_name(path)].append(path in top)
            extensions[PurePosixPath(path).suffix[1:].lower()].append(path in top)
    by_project = grouped_hits(projects)
    return CutoffReport(
        cutoff=k,
        queries={name: {'count': len(rows), **means(rows)} for name, rows in slices.items()},
        project_mean_file_recall=statistics.mean(group.recall for group in by_project.values()),
        projects=by_project,
        extensions=grouped_hits(extensions),
    )


def seen_queries(paths: Iterable[Path]) -> set[str]:
    return {example.query.casefold() for path in paths for example in load_fixture(path).examples}


def main(
    fixture: Annotated[Path, typer.Argument(help='directory with mix.json and eval.json')],
    result: Annotated[Path, typer.Argument(help='ranked --eval-format json output')],
    baseline: Annotated[Path | None, typer.Option(help='second ranked output to score the same way')] = None,
    k: Annotated[list[int] | None, typer.Option('-k', min=1, help='repeatable, default 1, 5 and 10')] = None,
    seen: Annotated[list[Path] | None, typer.Option(help='earlier eval.json bank, repeatable')] = None,
) -> None:
    bank, summary = labels(read_json(Manifest, fixture / 'mix.json'), read_json(Labels, fixture / 'eval.json'))
    queries = seen_queries(seen) if seen is not None else None
    cutoffs = sorted(set(k or [1, 5, 10]))
    report: dict[str, object] = {'corpus': summary}
    for name, path in [('result', result), ('baseline', baseline)]:
        if path:
            ranking = results(read_json(Evaluation, path), bank, summary.files, cutoffs[-1])
            report[name] = [evaluate(bank, ranking, cutoff, queries) for cutoff in cutoffs]
    emit(report, indent=2)


app = command(main, __doc__)

if __name__ == '__main__':
    app()
