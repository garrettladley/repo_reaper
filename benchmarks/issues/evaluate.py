"""Score one prepared task with a direct search or a replayed agent session."""

import json
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple, assert_never

from benchmarks.common.data import Record, json_sha256, parse_json, read_json, sha256
from benchmarks.issues import agent, trajectories
from benchmarks.issues.corpus import CORPUS_POLICY, isolated_environment, prepared_path
from benchmarks.issues.models import Labels, Prepared, Row, RunConfig, Span, Task
from benchmarks.issues.passages import budget_args, windows
from benchmarks.issues.patches import edits
from benchmarks.issues.queries import ripgrep, searches


class Coverage(Record):
    indexed_documents: int
    skipped_documents: int
    respect_gitignore: bool


class QueryResult(Record):
    query: str
    retrieved_docs: list[str]


class FileRetrieval(Record):
    queries: list[QueryResult]


class Evaluation(Record):
    file_retrieval: FileRetrieval
    corpus: Coverage | None = None
    passages: list[list[Span | None]] | None = None


class Selection(NamedTuple):
    """Search strings for one issue and the identity of the inputs that produced them."""

    literals: list[str]
    fingerprint: str
    seconds: float


class DirectProbes(NamedTuple):
    selection: Selection
    paths: list[str]


def select(job: RunConfig, task: Task) -> Selection:
    inputs: dict[str, object] = {'issue': task.issue, 'probes': job.probes}
    elapsed = 0.0
    match job.probes:
        case 'fixed':
            queries, literals = searches(task.issue, formats=job.formats)
            return Selection(literals, json_sha256(queries), 0.0)
        case 'recorded':
            literals = trajectories.probes(trajectories.checked(job.cache, task.id))
            inputs['source'] = trajectories.DIGESTS[task.id]
        case 'suggested':
            start = time.perf_counter()
            literals = agent.suggest(job.binary, task.issue, job.timeout)
            elapsed = time.perf_counter() - start
        case _:
            assert_never(job.probes)
    inputs['literals'] = literals
    return Selection(literals, json_sha256(inputs), elapsed)


def direct_probes(root: Path, selection: Selection) -> DirectProbes:
    """Run the candidate-count baseline once for the shared set of arguments."""
    return DirectProbes(selection, ripgrep(root, selection.literals) if selection.literals else [])


def load_prepared(dest: Path, task: Task) -> Prepared:
    data = read_json(Prepared, prepared_path(dest, task))
    if task.evidence is not None and data.relevant != task.evidence:
        raise ValueError('prepared evidence differs from pinned input')
    if data.queries['issue'] != task.issue:
        raise ValueError('prepared issue differs from pinned input')
    return data


def start_row(job: RunConfig, task: Task, data: Prepared, fingerprint: str) -> Row:
    row = Row(
        id=task.id,
        repo=task.repo,
        base=task.base,
        dataset=task.dataset,
        relevant=data.relevant,
        candidates=data.candidates,
        candidate_hits=data.candidate_hits,
        missing=data.missing,
        files=data.files,
        bytes=data.bytes,
        seconds=0.0,
        ranked={},
        query_hash=fingerprint,
        algo=job.algo,
        split=job.split,
        mode=job.action,
    )
    if task.language is not None:
        row.language = task.language
    if job.action == 'agent' or job.probes != 'fixed':
        row.issue_hash = sha256(task.issue)
        row.probes = job.probes
    return row


def patch_edits(task: Task) -> Labels:
    """Edit blocks of the fix. A repository question has none."""
    if task.patch is None:
        raise ValueError(f'no patch to locate edits for {task.id}')
    return edits(task.patch)


def search(job: RunConfig, dest: Path, queries: Sequence[str]) -> tuple[Evaluation, float]:
    # Do not expose the patch, changed paths or hunk lines to the ranker.
    request = {
        'local_root': str((dest / 'tree').resolve()),
        'examples': [
            {'query': query, 'query_shape': 'conceptual', 'narrative': '', 'results': []} for query in queries
        ],
    }
    with tempfile.NamedTemporaryFile(mode='w', dir=job.cache) as payload:
        json.dump(request, payload)
        payload.flush()
        args = [
            str(job.binary),
            '--evaluate',
            '--eval-data',
            payload.name,
            '--eval-format',
            'json',
            '--top-n',
            '10',
            '--respect-gitignore',
            'false',
        ]
        if job.lines is not None or job.context_lines is not None:
            args += ['--eval-passages', *budget_args(job.lines, job.context_lines)]
        if job.algo is not None:
            args += ['--ranking-algorithm', job.algo]
        env = isolated_environment(dest)
        start = time.perf_counter()
        output = subprocess.check_output(args, timeout=job.timeout, env=env)
        elapsed = time.perf_counter() - start
    return parse_json(Evaluation, output), elapsed


def evaluate_direct(job: RunConfig, task: Task, dest: Path, probes: DirectProbes | None = None) -> Row:
    """Search the whole tree with the issue formats, or with nothing but the selected arguments."""
    data = load_prepared(dest, task)
    queries, literals, rg = data.queries, data.literals, data.rg
    if probes is None:
        if job.formats:
            if searches(task.issue) != (queries, literals):
                raise ValueError('prepared queries differ from pinned input')
            queries, _ = searches(task.issue, formats=True)
        row = start_row(job, task, data, json_sha256(queries))
    else:
        literals, rg = probes.selection.literals, probes.paths[:10]
        queries = {'first_probe': literals[0] if literals else '', 'literals': ' '.join(literals)}
        row = start_row(job, task, data, probes.selection.fingerprint)
        row.suggest_seconds = probes.selection.seconds
        row.probe_count = len(literals)
        row.candidates = len(probes.paths)
        row.candidate_hits = len(set(probes.paths) & data.relevant.keys())
    row.corpus_policy = CORPUS_POLICY
    report, row.seconds = search(job, dest, list(queries.values()))
    corpus = report.corpus
    if corpus is not None:
        if corpus.indexed_documents != data.files or corpus.skipped_documents != 0 or corpus.respect_gitignore:
            raise ValueError(f'unexpected corpus coverage for {task.id}')
        row.checked_count = True
    results = report.file_retrieval.queries
    if [result.query for result in results] != list(queries.values()):
        raise ValueError('query count or order changed')
    ranked = {key: result.retrieved_docs for key, result in zip(queries, results, strict=True)}
    if any(len(set(paths)) != len(paths) or len(paths) > 10 for paths in [*ranked.values(), rg]):
        raise ValueError('duplicate paths or cutoff exceeded')
    if probes is not None and not literals and (any(ranked.values()) or rg):
        raise ValueError('a session with no probes must be a miss')
    if job.lines is not None or job.context_lines is not None:
        blocks = patch_edits(task)
        if blocks.keys() != data.relevant.keys():
            raise ValueError('different file and edit targets')
        if report.passages is None:
            raise ValueError('passages missing from the evaluation')
        selected = windows(report.passages, ranked, dest / 'tree', literals, job.lines, job.context_lines)
        row.lines = job.lines
        row.context_lines = job.context_lines
        row.edits = blocks
        row.windows = selected
    row.ranked = {**ranked, 'rg': rg}
    return row


def evaluate_agent(job: RunConfig, task: Task, dest: Path) -> Row:
    """Rerank the ripgrep output for the selected arguments, using the issue as the query."""
    data = load_prepared(dest, task)
    selection = select(job, task)
    session = agent.evaluate(job, dest / 'tree', task.issue, selection.literals, data.relevant)
    row = start_row(job, task, data, selection.fingerprint)
    row.ranked = session.ranked
    row.candidates = session.candidates
    row.candidate_hits = session.candidate_hits
    row.candidate_counts = session.candidate_counts
    row.seconds = session.seconds + selection.seconds
    row.suggest_seconds = selection.seconds
    row.rg_seconds = session.rg_seconds
    row.rerank_seconds = session.rerank_seconds
    row.count_rg_seconds = session.count_rg_seconds
    row.input_bytes = session.input_bytes
    row.json_bytes = session.json_bytes
    row.context = agent.CONTEXT
    row.transport = job.transport
    row.lines = job.lines
    row.context_lines = job.context_lines
    if task.evidence is None:
        row.edits = patch_edits(task)
        row.windows = {query: {'rr': spans} for query, spans in session.spans.items()}
    return row
