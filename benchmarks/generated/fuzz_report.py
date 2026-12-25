"""Summarize perf_fuzz JSONL and compare runs on identical inputs.

Timings and retrieval scores describe the larger input of each pair. A failed
check stops the harness and is reported only on stderr, so pass --log to verify
that a run finished.
"""

import argparse
import json
import shlex
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

from benchmarks.generated.fuzz_rows import CUMULATIVE, completion, load
from benchmarks.generated.fuzz_summary import Case, Comparison, MaybeScores, Report, Run, Section, summarize

IR = ('hit', 'mrr', 'precision', 'recall', 'f1')


def table(header: Iterable[object], rows: Iterable[Iterable[object]]) -> None:
    text = [[str(cell) for cell in row] for row in [header, *rows]]
    widths = [max(map(len, column)) for column in zip(*text, strict=True)]
    for row in text:
        print(
            '  '
            + '  '.join(
                cell.ljust(width) if i == 0 else cell.rjust(width)
                for i, (cell, width) in enumerate(zip(row, widths, strict=True))
            ).rstrip()
        )


def us(ns: float) -> str:
    return f'{ns / 1000:,.1f}'


def num(value: float | None) -> str:
    return 'n/a' if value is None else f'{value:.3f}'


def cells(values: Mapping[str, float | None], keys: Iterable[str]) -> list[str]:
    return [num(values.get(key)) for key in keys]


def headline(group: Section) -> tuple[list[object], MaybeScores]:
    """Return the case counts and mean scores that summarize a group in one table row."""
    quality = group['quality']
    if 'episodes' in quality:
        return [group['cases']], quality['final']
    return [group['cases'], quality['scored']], {
        'hit': quality.get('hit'),
        'mrr': quality.get('mrr'),
        'precision': quality.get('precision'),
        'recall': quality.get('recall'),
        'f1': quality.get('f1'),
    }


def print_replay(case: Case) -> None:
    print(f'    {case["replay"]}')
    if '--replay' not in shlex.split(case['replay']):
        print('    No capture was saved. This regenerates the input, so confirm that the digest matches')


def print_timing(run: Run) -> None:
    stages = run['stages']
    if run['settings']['check_only']:
        print('\nTiming: not measured (--check-only), so alarms are unknown')
        return
    print(f'\nTiming, us per case at the larger size. {run["alarm_cases"]}/{run["cases"]} cases have an alarm')
    table(
        ['stage', 'cases', 'median', 'p95', 'max', 'median growth', 'growth alarms', 'slow alarms'],
        [
            [
                name,
                s['cases'],
                us(s['median_ns']),
                us(s['p95_ns']),
                us(s['max_ns']),
                f'{s["median_growth"]:.2f}',
                s['growth_alarms'],
                s['slow_alarms'],
            ]
            for name, s in stages.items()
        ],
    )
    label = 'Worst alarm'
    worst = {name: alarm for name, s in stages.items() if (alarm := s['worst_alarm'])}
    if not worst:
        label, name = 'Slowest', max(stages, key=lambda name: stages[name]['max_ns'])
        worst = {name: stages[name]['worst']}
    for name, case in worst.items():
        print(
            f'  {label} in {name}: {us(case["ns"])} us, growth {case["growth"]:.2f}, '
            f'{case["kind"]}/{case["language"]}, digest {case["digest"]}'
        )
        print_replay(case)


def print_quality(run: Run) -> None:
    quality, k = run['quality'], run['settings']['k']
    gated = run['settings']['gated'] is True
    if 'episodes' not in quality:
        print(
            f'\nLiteral-label proxy at {k}: {quality["scored"]}/{quality["cases"]} cases scored, '
            f'{quality["unlabeled"]} have no labeled file, {quality["unmeasured"]} have no recorded ranks'
        )
        if quality['scored']:
            print(
                f'  {quality["labels"]} file labels. {quality["more_labels_than_k"]} cases have more labels than k, '
                'which caps their recall'
            )
            table(['mean over scored cases', *IR], [['ranked', *cells(headline(run)[1], IR)]])
        return
    print(
        f'\n{"Availability-gated" if gated else "Scripted upper bound"} cumulative recall, '
        f'mean over all {quality["episodes"]} episodes ({quality["file_labels"]} file labels)'
    )
    if not gated:
        print('  Every scripted search ran. Whether its query was available at that point was not recorded')
    print(
        '  Searches come from a generated script, not a model. Passage credit uses excerpts of up to 21 lines '
        'for ranked\n  searches and matched lines otherwise. Line credit uses one selected line per result'
    )
    table(
        ['', *CUMULATIVE],
        [
            ['issue search', *cells(quality['issue'], CUMULATIVE)],
            ['all searches', *cells(quality['final'], CUMULATIVE)],
        ],
    )
    print(
        '  Hits and misses count issued searches by whether they returned a labeled file. Empty is part of '
        'misses.\n  P/R/F1 average issued searches only. Cumulative columns average all episodes'
    )
    table(
        ['step', 'mode', 'available', 'unavailable', 'absent', 'hits', 'misses', 'empty', 'P', 'R', 'F1', *CUMULATIVE],
        [
            [
                s['step'],
                '/'.join(sorted(s['modes'])),
                s['searches'] if gated else 'unknown',
                s['unavailable'] if gated else 'unknown',
                s['absent'],
                s['hits'],
                s['misses'],
                s['empty'],
                *cells(s['per_search'], ('precision', 'recall', 'f1')),
                *cells(s['cumulative'], CUMULATIVE),
            ]
            for s in quality['steps']
        ],
    )


def print_groups(run: Run, label: str, groups: Mapping[str, Section]) -> None:
    timed, agent = not run['settings']['check_only'], run['settings']['suite'] == 'agent'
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
            stage, s = max(group['stages'].items(), key=lambda item: item[1]['p95_ns'])
            row += [group['alarm_cases'], stage, us(s['median_ns']), us(s['p95_ns'])]
        rows.append(row)
    print()
    table(header, rows)


def print_comparison(c: Comparison) -> None:
    print(
        f'\nBaseline: {c["matched"]} identical inputs, {c["current_only"]} without a baseline. Timing pairs: '
        f'{c["timed"]} used, {c["check_only"]} check-only, {c["different_settings"]} with different settings. '
        f'Retrieval pairs: {c["scored"]} scored, {c["unscored"]} not comparable'
    )
    if c['stages']:
        table(
            ['current/baseline time', 'cases', 'median', 'p95', 'slower', 'faster'],
            [
                [name, s['cases'], f'{s["median_ratio"]:.3f}', f'{s["p95_ratio"]:.3f}', s['slower'], s['faster']]
                for name, s in c['stages'].items()
            ],
        )
        name, case = max(
            ((name, s['worst']) for name, s in c['stages'].items()),
            key=lambda item: item[1]['ns'] - item[1]['baseline_ns'],
        )
        if case['ratio'] > 1:
            print(
                f'  Largest slowdown in {name}: {us(case["baseline_ns"])} to {us(case["ns"])} us '
                f'({case["ratio"]:.3f}x), {case["kind"]}/{case["language"]}, digest {case["digest"]}'
            )
            print_replay(case)
    if c['quality']:
        table(
            ['paired retrieval', 'cases', 'unmeasured', 'baseline', 'current', 'wins', 'losses'],
            [
                [
                    name,
                    q['cases'],
                    q['unmeasured'],
                    num(q.get('baseline')),
                    num(q.get('current')),
                    q.get('wins', 'n/a'),
                    q.get('losses', 'n/a'),
                ]
                for name, q in c['quality'].items()
            ],
        )


def print_report(report: Report) -> None:
    print(f'{report["cases"]} completed cases. Completion: {report["completion"]}')
    for run in report['runs']:
        s = run['settings']
        print(
            f'\n== {s["suite"]}: {run["cases"]} cases, {s["mode"]} index, k={s["k"]}, '
            f'{s["bytes"][0]} to {s["bytes"][1]} bytes{", deep" if s["deep"] else ""}, '
            f'seeds {", ".join(map(str, run["seeds"]))}'
        )
        if not s['check_only']:
            print(
                f'   {s["samples"]} samples, growth factor {s["factor"]}, floor {s["floor_us"]} us, '
                f'slow limit {str(s["slow_us"]) + " us" if s["slow_us"] else "disabled"}'
            )
        print_quality(run)
        print_timing(run)
        print_groups(run, 'family', run['kind'])
        print_groups(run, 'language', run['language'])
        if 'comparison' in run:
            print_comparison(run['comparison'])
    if 'baseline_only' in report:
        print(f'\n{report["baseline_only"]} baseline inputs are absent from the current run')


class Args(argparse.Namespace):
    result: Path
    baseline: Path | None
    log: list[Path]
    json: bool


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('result', type=Path, help='perf_fuzz stdout')
    parser.add_argument('--baseline', type=Path, help='earlier stdout, matched by input digest')
    parser.add_argument(
        '--log',
        action='append',
        type=Path,
        default=[],
        help='perf_fuzz stderr for result, repeat once per concatenated shard',
    )
    parser.add_argument('--json', action='store_true', help='print every stage of every family and language')
    args = parser.parse_args(namespace=Args())
    try:
        rows = load(args.result)
        problems = completion(rows, args.log) if args.log else []
        if not rows:
            problems.append(f'{args.result}: no completed cases')
        report = summarize(rows, load(args.baseline) if args.baseline else None)
    except (OSError, ValueError) as error:
        sys.exit(f'error: {error}')
    report['completion'] = 'FAILED' if problems else 'verified' if args.log else 'unverified, no --log given'
    report['problems'] = problems
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_report(report)
    if problems:
        sys.exit('error: ' + '\nerror: '.join(problems))


if __name__ == '__main__':
    main()
