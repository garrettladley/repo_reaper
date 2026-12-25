"""Run one binary, or a candidate and its reference, over the same selected tasks."""

from contextlib import ExitStack
from dataclasses import replace
from typing import NamedTuple, TextIO

from benchmarks.common.cli import emit, err, progress
from benchmarks.common.data import file_sha256, read_jsonl
from benchmarks.common.process import alternate
from benchmarks.issues.corpus import CORPUS_POLICY, evaluation_tree
from benchmarks.issues.evaluate import direct_probes, evaluate_agent, evaluate_direct, select
from benchmarks.issues.models import Row, RunConfig, Task


class OpenRun(NamedTuple):
    job: RunConfig
    tag: str
    previous: dict[str, Row]
    output: TextIO


def read_previous(job: RunConfig, tag: str, selected: list[Task]) -> dict[str, Row]:
    """Load rows to resume, refusing any that used other settings."""
    previous: dict[str, Row] = {}
    for row in read_jsonl(Row, job.output):
        if (row.binary, row.algo, row.split) != (tag, job.algo, job.split):
            raise ValueError('resume requires the same binary, algorithm and split')
        if ('run' if row.mode is None else row.mode) != job.action:
            raise ValueError('different evaluation mode')
        if job.action == 'run' and row.corpus_policy != CORPUS_POLICY:
            raise ValueError('different corpus policy, use a fresh output')
        if ('fixed' if row.probes is None else row.probes) != job.probes:
            raise ValueError('different agent probe strategy')
        if ('lines' if row.transport is None else row.transport) != job.transport:
            raise ValueError('different agent input format')
        if row.lines != job.lines or row.context_lines != job.context_lines:
            raise ValueError('different passage budget')
        if row.id in previous:
            raise ValueError('duplicate task in previous run')
        previous[row.id] = row
    if not previous.keys() <= {task.id for task in selected}:
        raise ValueError('incompatible task list')
    return previous


def open_run(job: RunConfig, selected: list[Task], streams: ExitStack[bool | None]) -> OpenRun:
    tag = file_sha256(job.binary)
    previous = read_previous(job, tag, selected) if job.resume and job.output.exists() else {}
    output = streams.enter_context(job.output.open('a' if job.resume else 'x'))
    return OpenRun(job, tag, previous, output)


def run(config: RunConfig, selected: list[Task]) -> None:
    jobs = [config]
    if config.reference:
        binary, output = config.reference
        if output.resolve() == config.output.resolve():
            raise ValueError('reference and candidate require distinct outputs')
        jobs.append(replace(config, binary=binary, output=output, algo=None, lines=None, context_lines=None))
    for job in jobs:
        if not job.resume and job.output.exists():
            raise FileExistsError(job.output)
    with ExitStack() as streams, progress() as bar:
        runs = [open_run(job, selected, streams) for job in jobs]
        counter = bar.add_task('tasks', total=len(selected))
        for turn, task in enumerate(selected):
            run_task(config, runs, task, turn)
            # Redraw only between tasks, never while a search is timed.
            bar.advance(counter)
            bar.refresh()


def run_task(config: RunConfig, runs: list[OpenRun], task: Task, turn: int) -> None:
    """Score one task with every output that lacks it, sharing one tree."""
    # A paired direct run shares one selector, even if the reference
    # predates suggestion support or has different heuristics.
    shared = select(config, task) if config.action == 'run' and config.probes != 'fixed' else None
    pending = []
    for current in runs:
        old = current.previous.get(task.id)
        if old is None:
            pending.append(current)
            continue
        if old.base != task.base or old.query_hash != (shared or select(current.job, task)).fingerprint:
            raise ValueError('cannot resume a different benchmark')
    if not pending:
        return
    with evaluation_tree(config.cache, task, config.transient) as dest:
        probes = direct_probes(dest / 'tree', shared) if shared else None
        for job, tag, _, stream in alternate(pending, turn):
            row = evaluate_agent(job, task, dest) if job.action == 'agent' else evaluate_direct(job, task, dest, probes)
            row.binary = tag
            emit(row, file=stream, flush=True)
            err.print(task.id, job.output.name, f'{row.seconds:.3f}s')
