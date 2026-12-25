"""Summarize perf_fuzz JSONL and compare runs on identical inputs.

Timings and retrieval scores describe the larger input of each pair. A failed
check stops the harness and is reported only on stderr, so pass --log to verify
that a run finished.
"""

import shlex
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Annotated

import typer

from benchmarks.common.cli import command, emit, fail, out, table
from benchmarks.generated.fuzz_rows import CUMULATIVE, completion, load
from benchmarks.generated.fuzz_summary import (
    AgentQuality,
    Case,
    Comparison,
    MaybeScores,
    Report,
    Run,
    Section,
    summarize,
)

IR = ('hit', 'mrr', 'precision', 'recall', 'f1')


def us(ns: float) -> str:
    return f'{ns / 1000:,.1f}'


def num(value: float | None) -> str:
    return 'n/a' if value is None else f'{value:.3f}'


def cells(values: Mapping[str, float | None], keys: Iterable[str]) -> list[str]:
    return [num(values.get(key)) for key in keys]


def headline(group: Section) -> tuple[list[object], MaybeScores]:
    """Return the case counts and mean scores that summarize a group in one table row."""
    quality = group.quality
    if isinstance(quality, AgentQuality):
        return [group.cases], quality.final
    return [group.cases, quality.scored], {
        'hit': quality.hit,
        'mrr': quality.mrr,
        'precision': quality.precision,
        'recall': quality.recall,
        'f1': quality.f1,
    }


def print_replay(case: Case) -> None:
    out.print(f'    {case.replay}')
    if '--replay' not in shlex.split(case.replay):
        out.print('    No capture was saved. This regenerates the input, so confirm that the digest matches')


def print_timing(run: Run) -> None:
    stages = run.stages
    if run.settings.check_only:
        out.print('\nTiming: not measured (--check-only), so alarms are unknown')
        return
    out.print(f'\nTiming, us per case at the larger size. {run.alarm_cases}/{run.cases} cases have an alarm')
    table(
        ['stage', 'cases', 'median', 'p95', 'max', 'median growth', 'growth alarms', 'slow alarms'],
        [
            [
                name,
                s.cases,
                us(s.median_ns),
                us(s.p95_ns),
                us(s.max_ns),
                f'{s.median_growth:.2f}',
                s.growth_alarms,
                s.slow_alarms,
            ]
            for name, s in stages.items()
        ],
    )
    label = 'Worst alarm'
    worst = {name: alarm for name, s in stages.items() if (alarm := s.worst_alarm)}
    if not worst:
        label, name = 'Slowest', max(stages, key=lambda name: stages[name].max_ns)
        worst = {name: stages[name].worst}
    for name, case in worst.items():
        out.print(
            f'  {label} in {name}: {us(case.ns)} us, growth {case.growth:.2f}, '
            f'{case.kind}/{case.language}, digest {case.digest}'
        )
        print_replay(case)


def print_quality(run: Run) -> None:
    quality, k = run.quality, run.settings.k
    gated = run.settings.gated is True
    if not isinstance(quality, AgentQuality):
        out.print(
            f'\nLiteral-label proxy at {k}: {quality.scored}/{quality.cases} cases scored, '
            f'{quality.unlabeled} have no labeled file, {quality.unmeasured} have no recorded ranks'
        )
        if quality.scored:
            out.print(
                f'  {quality.labels} file labels. {quality.more_labels_than_k} cases have more labels than k, '
                'which caps their recall'
            )
            table(['mean over scored cases', *IR], [['ranked', *cells(headline(run)[1], IR)]])
        return
    out.print(
        f'\n{"Availability-gated" if gated else "Scripted upper bound"} cumulative recall, '
        f'mean over all {quality.episodes} episodes ({quality.file_labels} file labels)'
    )
    if not gated:
        out.print('  Every scripted search ran. Whether its query was available at that point was not recorded')
    out.print(
        '  Searches come from a generated script, not a model. Passage credit uses excerpts of up to 21 lines '
        'for ranked\n  searches and matched lines otherwise. Line credit uses one selected line per result'
    )
    table(
        ['', *CUMULATIVE],
        [
            ['issue search', *cells(quality.issue, CUMULATIVE)],
            ['all searches', *cells(quality.final, CUMULATIVE)],
        ],
    )
    out.print(
        '  Hits and misses count issued searches by whether they returned a labeled file. Empty is part of '
        'misses.\n  P/R/F1 average issued searches only. Cumulative columns average all episodes'
    )
    table(
        ['step', 'mode', 'available', 'unavailable', 'absent', 'hits', 'misses', 'empty', 'P', 'R', 'F1', *CUMULATIVE],
        [
            [
                s.step,
                '/'.join(sorted(s.modes)),
                s.searches if gated else 'unknown',
                s.unavailable if gated else 'unknown',
                s.absent,
                s.hits,
                s.misses,
                s.empty,
                *cells(s.per_search, ('precision', 'recall', 'f1')),
                *cells(s.cumulative, CUMULATIVE),
            ]
            for s in quality.steps
        ],
    )


def print_groups(run: Run, label: str, groups: Mapping[str, Section]) -> None:
    timed, agent = not run.settings.check_only, run.settings.suite == 'agent'
    keys = CUMULATIVE if agent else IR
    header = [
        label,
        'cases',
        *([] if agent else ['scored']),
        *keys,
        *(['alarm cases', 'slowest stage', 'median us', 'p95 us'] if timed else []),
    ]
    rows = []
    for name, group in groups.items():
        counts, scores = headline(group)
        row = [name, *counts, *cells(scores, keys)]
        if timed:
            stage, s = max(group.stages.items(), key=lambda item: item[1].p95_ns)
            row += [group.alarm_cases, stage, us(s.median_ns), us(s.p95_ns)]
        rows.append(row)
    out.print()
    table(header, rows)


def print_comparison(c: Comparison) -> None:
    out.print(
        f'\nBaseline: {c.matched} identical inputs, {c.current_only} without a baseline. Timing pairs: '
        f'{c.timed} used, {c.check_only} check-only, {c.different_settings} with different settings. '
        f'Retrieval pairs: {c.scored} scored, {c.unscored} not comparable'
    )
    if c.stages:
        table(
            ['current/baseline time', 'cases', 'median', 'p95', 'slower', 'faster'],
            [
                [name, s.cases, f'{s.median_ratio:.3f}', f'{s.p95_ratio:.3f}', s.slower, s.faster]
                for name, s in c.stages.items()
            ],
        )
        name, case = max(
            ((name, s.worst) for name, s in c.stages.items()),
            key=lambda item: item[1].ns - item[1].baseline_ns,
        )
        if case.ratio > 1:
            out.print(
                f'  Largest slowdown in {name}: {us(case.baseline_ns)} to {us(case.ns)} us '
                f'({case.ratio:.3f}x), {case.kind}/{case.language}, digest {case.digest}'
            )
            print_replay(case)
    if c.quality:
        table(
            ['paired retrieval', 'cases', 'unmeasured', 'baseline', 'current', 'wins', 'losses'],
            [
                [
                    name,
                    q.cases,
                    q.unmeasured,
                    num(q.baseline),
                    num(q.current),
                    'n/a' if q.wins is None else q.wins,
                    'n/a' if q.losses is None else q.losses,
                ]
                for name, q in c.quality.items()
            ],
        )


def print_report(report: Report) -> None:
    out.print(f'{report.cases} completed cases. Completion: {report.completion}')
    for run in report.runs:
        s = run.settings
        out.print(
            f'\n== {s.suite}: {run.cases} cases, {s.mode} index, k={s.k}, '
            f'{s.bytes[0]} to {s.bytes[1]} bytes{", deep" if s.deep else ""}, '
            f'seeds {", ".join(map(str, run.seeds))}',
            style='bold',
        )
        if not s.check_only:
            out.print(
                f'   {s.samples} samples, growth factor {s.factor}, floor {s.floor_us} us, '
                f'slow limit {str(s.slow_us) + " us" if s.slow_us else "disabled"}'
            )
        print_quality(run)
        print_timing(run)
        print_groups(run, 'family', run.kind)
        print_groups(run, 'language', run.language)
        if run.comparison is not None:
            print_comparison(run.comparison)
    if report.baseline_only is not None:
        out.print(f'\n{report.baseline_only} baseline inputs are absent from the current run')


def main(
    result: Annotated[Path, typer.Argument(help='perf_fuzz stdout')],
    baseline: Annotated[Path | None, typer.Option(help='earlier stdout, matched by input digest')] = None,
    log: Annotated[
        list[Path] | None, typer.Option(help='perf_fuzz stderr for result, repeat once per concatenated shard')
    ] = None,
    as_json: Annotated[bool, typer.Option('--json', help='print every stage of every family and language')] = False,
) -> None:
    logs = log or []
    try:
        rows = load(result)
        problems = completion(rows, logs) if logs else []
        if not rows:
            problems.append(f'{result}: no completed cases')
        report = summarize(rows, load(baseline) if baseline else None)
    except (OSError, ValueError) as error:
        fail(str(error))
    report.completion = 'FAILED' if problems else 'verified' if logs else 'unverified, no --log given'
    report.problems = problems
    if as_json:
        emit(report, indent=2)
    else:
        print_report(report)
    if problems:
        fail('\nerror: '.join(problems))


app = command(main, __doc__)

if __name__ == '__main__':
    app()
