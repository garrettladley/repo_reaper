"""Score one prepared task with a direct search or a replayed agent session."""

import json
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple, TypedDict

from benchmarks.common.data import json_sha256, parse_json, read_json, sha256
from benchmarks.issues import agent, trajectories
from benchmarks.issues.corpus import CORPUS_POLICY, isolated_environment, prepared_path
from benchmarks.issues.models import Prepared, Row, RunConfig, Span, Task
from benchmarks.issues.passages import budget_args, windows
from benchmarks.issues.patches import edits
from benchmarks.issues.queries import ripgrep, searches


class Coverage(TypedDict):
    indexed_documents: int
    skipped_documents: int
    respect_gitignore: bool


class QueryResult(TypedDict):
    query: str
    retrieved_docs: list[str]


class FileRetrieval(TypedDict):
    queries: list[QueryResult]


class RequiredEvaluation(TypedDict):
    file_retrieval: FileRetrieval


class Evaluation(RequiredEvaluation, total=False):
    corpus: Coverage
    passages: list[list[Span | None]]


class Selection(NamedTuple):
    """Search strings for one issue and the identity of the inputs that produced them."""

    literals: list[str]
    fingerprint: str
    seconds: float


class DirectProbes(NamedTuple):
    selection: Selection
    paths: list[str]


def select(job: RunConfig, task: Task) -> Selection:
    if job.probes == 'fixed':
        queries, literals = searches(task['issue'], formats=job.formats)
        return Selection(literals, json_sha256(queries), 0.0)
    inputs: dict[str, object] = {'issue': task['issue'], 'probes': job.probes}
    elapsed = 0.0
    if job.probes == 'recorded':
        literals = trajectories.probes(trajectories.checked(job.cache, task['id']))
        inputs['source'] = trajectories.DIGESTS[task['id']]
    else:
        start = time.perf_counter()
        literals = agent.suggest(job.binary, task['issue'], job.timeout)
        elapsed = time.perf_counter() - start
    inputs['literals'] = literals
    return Selection(literals, json_sha256(inputs), elapsed)


def direct_probes(root: Path, selection: Selection) -> DirectProbes:
    """Run the candidate-count baseline once for the shared set of arguments."""
    return DirectProbes(selection, ripgrep(root, selection.literals) if selection.literals else [])


def load_prepared(dest: Path, task: Task) -> Prepared:
    data = read_json(Prepared, prepared_path(dest, task))
    if 'evidence' in task and data['relevant'] != task['evidence']:
        raise ValueError('prepared evidence differs from pinned input')
    if data['queries']['issue'] != task['issue']:
        raise ValueError('prepared issue differs from pinned input')
    return data


def start_row(job: RunConfig, task: Task, data: Prepared, fingerprint: str) -> Row:
    row = Row(
        id=task['id'],
        repo=task['repo'],
        base=task['base'],
        dataset=task['dataset'],
        relevant=data['relevant'],
        candidates=data['candidates'],
        candidate_hits=data['candidate_hits'],
        missing=data['missing'],
        files=data['files'],
        bytes=data['bytes'],
        seconds=0.0,
        ranked={},
        query_hash=fingerprint,
        algo=job.algo,
        split=job.split,
        mode=job.action,
    )
    if 'language' in task:
        row['language'] = task['language']
    if job.action == 'agent' or job.probes != 'fixed':
        row.update({'issue_hash': sha256(task['issue']), 'probes': job.probes})
    return row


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
    queries, literals, rg = data['queries'], data['literals'], data['rg']
    if probes is None:
        if job.formats:
            if searches(task['issue']) != (queries, literals):
                raise ValueError('prepared queries differ from pinned input')
            queries, _ = searches(task['issue'], formats=True)
        row = start_row(job, task, data, json_sha256(queries))
    else:
        literals, rg = probes.selection.literals, probes.paths[:10]
        queries = {'first_probe': literals[0] if literals else '', 'literals': ' '.join(literals)}
        row = start_row(job, task, data, probes.selection.fingerprint)
        row.update(
            {
                'suggest_seconds': probes.selection.seconds,
                'probe_count': len(literals),
                'candidates': len(probes.paths),
                'candidate_hits': len(set(probes.paths) & data['relevant'].keys()),
            }
        )
    row['corpus_policy'] = CORPUS_POLICY
    report, row['seconds'] = search(job, dest, list(queries.values()))
    if 'corpus' in report:
        corpus = report['corpus']
        if (
            corpus['indexed_documents'] != data['files']
            or corpus['skipped_documents'] != 0
            or corpus['respect_gitignore']
        ):
            raise ValueError(f'unexpected corpus coverage for {task["id"]}')
        row['checked_count'] = True
    results = report['file_retrieval']['queries']
    if [result['query'] for result in results] != list(queries.values()):
        raise ValueError('query count or order changed')
    ranked = {key: result['retrieved_docs'] for key, result in zip(queries, results, strict=True)}
    if any(len(set(paths)) != len(paths) or len(paths) > 10 for paths in [*ranked.values(), rg]):
        raise ValueError('duplicate paths or cutoff exceeded')
    if probes is not None and not literals and (any(ranked.values()) or rg):
        raise ValueError('a session with no probes must be a miss')
    if job.lines is not None or job.context_lines is not None:
        blocks = edits(task['patch'])
        if blocks.keys() != data['relevant'].keys():
            raise ValueError('different file and edit targets')
        selected = windows(report['passages'], ranked, dest / 'tree', literals, job.lines, job.context_lines)
        row.update({'lines': job.lines, 'context_lines': job.context_lines, 'edits': blocks, 'windows': selected})
    row['ranked'] = {**ranked, 'rg': rg}
    return row


def evaluate_agent(job: RunConfig, task: Task, dest: Path) -> Row:
    """Rerank the ripgrep output for the selected arguments, using the issue as the query."""
    data = load_prepared(dest, task)
    selection = select(job, task)
    session = agent.evaluate(job, dest / 'tree', task['issue'], selection.literals, data['relevant'])
    row = start_row(job, task, data, selection.fingerprint)
    row.update(
        {
            'ranked': session['ranked'],
            'candidates': session['candidates'],
            'candidate_hits': session['candidate_hits'],
            'candidate_counts': session['candidate_counts'],
            'seconds': session['seconds'] + selection.seconds,
            'suggest_seconds': selection.seconds,
            'rg_seconds': session['rg_seconds'],
            'rerank_seconds': session['rerank_seconds'],
            'count_rg_seconds': session['count_rg_seconds'],
            'input_bytes': session['input_bytes'],
            'json_bytes': session['json_bytes'],
            'context': agent.CONTEXT,
            'transport': job.transport,
            'lines': job.lines,
            'context_lines': job.context_lines,
        }
    )
    if 'evidence' not in task:
        row.update(
            {
                'edits': edits(task['patch']),
                'windows': {query: {'rr': spans} for query, spans in session['spans'].items()},
            }
        )
    return row
