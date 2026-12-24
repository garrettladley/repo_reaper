#!/usr/bin/env python3
"""Summarize perf_fuzz JSONL and compare runs on identical inputs.

Timings and retrieval scores describe the larger input of each pair. A failed
check stops the harness and is reported only on stderr, so pass --log to verify
that a run finished.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import shlex
import statistics
import sys

SETTINGS = ('samples', 'factor', 'floor_us', 'slow_us')
IDENTITY = ('suite', 'seed', 'id', 'kind', 'language', 'bytes', 'files', 'targets', 'mode', 'k',
            'query_bytes', 'pattern_bytes', 'regex_hits')
CUMULATIVE = dict(file='cumulative_recall', passage='cumulative_span_recall', line='cumulative_focus_recall')
FINISHED = re.compile(r'^(\d+) pairs checked, (\d+) timing candidates in ', re.M)


def validate(row):
    missing = {*IDENTITY, *SETTINGS, 'digest', 'ranked', 'actions', 'timings', 'growth', 'slow'} - row.keys()
    if missing:
        raise ValueError(f'missing {", ".join(sorted(missing))}')
    if not row['timings'] and (row['growth'] or row['slow']):
        raise ValueError('timing alarm without timings')
    actions = row['actions']
    if row['suite'] not in ('ir', 'agent') or bool(actions) != (row['suite'] == 'agent'):
        raise ValueError('suite and actions disagree')
    if len({'issued' in action for action in actions}) > 1:
        raise ValueError('availability recorded for only some searches')
    for i, action in enumerate(actions):
        if action.get('issued', True):
            continue
        before = actions[i - 1] if i else {}
        if (action['files'] or action['first_relevant'] is not None or
                any(action.get(key, 0) != before.get(key, 0) for key in CUMULATIVE.values())):
            raise ValueError('credit for a search that was not issued')
    ranks = row.get('literal_ranks')
    if ranks and (len(ranks) > row['targets'] or ranks != sorted(set(ranks)) or
                  not 1 <= ranks[0] <= ranks[-1] <= row['ranked']):
        raise ValueError('invalid literal ranks')


def load(path):
    rows = {}
    for number, line in enumerate(path.read_text().splitlines(), 1):
        try:
            row = json.loads(line)
            validate(row)
            if row['digest'] in rows:
                raise ValueError(f"duplicate input {row['digest']}")
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ValueError(f'{path}:{number}: {error}') from error
        rows[row['digest']] = row
    return rows


def completion(rows, logs):
    """Return problems found by checking stderr against the completed rows."""
    problems, checked, flagged = [], 0, 0
    for path in logs:
        text = path.read_text()
        found = FINISHED.findall(text)
        if len(found) != 1:
            errors = [line for line in text.splitlines() if line.startswith('Error:')]
            problems.append(f'{path}: ' + ('; '.join(errors) or f'{len(found)} completion lines, expected 1'))
            continue
        checked += int(found[0][0])
        flagged += int(found[0][1])
    alarms = sum(bool(row['growth'] or row['slow']) for row in rows.values())
    if not problems and (checked, flagged) != (len(rows), alarms):
        problems.append(f'logs report {checked} cases and {flagged} alarms, JSONL has {len(rows)} and {alarms}')
    return problems


def deep(row):
    # Older rows omit the setting, but only a deep run times complete builds.
    return bool(row.get('deep')) or any(t['stage'] == 'build' for t in row['timings'])


def gated(row):
    return 'issued' in row['actions'][0] if row['actions'] else None


def settings(row):
    return dict(suite=row['suite'], mode=row['mode'], k=row['k'], bytes=tuple(row['bytes']), deep=deep(row),
                **{key: row[key] for key in SETTINGS}, check_only=not row['timings'], gated=gated(row))


def replay(row):
    command = ['cargo', 'run', '--release', '-p', 'repo-reaper-core', '--example', 'perf_fuzz', '--']
    if row.get('capture'):
        command += ['--replay', row['capture']]
    else:
        # This depends on the generator being unchanged. Verify the digest.
        command += ['--suite', row['suite'], '--seed', row['seed'], '--start', row['id'], '--cases', 1,
                    '--small', row['bytes'][0], '--large', row['bytes'][1], '--top-n', row['k']]
        command += ['--fields'] if row['mode'] == 'Ranked' else []
    for key in SETTINGS:
        command += ['--' + key.replace('_', '-'), row[key]]
    return shlex.join(map(str, command + (['--deep'] if deep(row) else [])))


def p95(values):
    return sorted(values)[(95 * len(values) + 99) // 100 - 1]  # nearest rank


def describe(row, **values):
    return dict({key: row[key] for key in ('id', 'kind', 'language', 'digest')}, **values, replay=replay(row))


def stage_times(rows):
    stages = defaultdict(list)
    for row in rows:
        for timing in row['timings']:
            stages[timing['stage']].append((timing, row))
    result = {}
    for stage, samples in stages.items():
        times = [t['large_ns'] for t, _ in samples]
        alarms = [(t, r) for t, r in samples if stage in r['growth'] or stage in r['slow']]

        def worst(group):
            timing, row = max(group, key=lambda item: item[0]['large_ns'])
            return describe(row, ns=timing['large_ns'], growth=timing['normalized_growth'])
        result[stage] = dict(
            cases=len(samples), median_ns=statistics.median(times), p95_ns=p95(times), max_ns=max(times),
            median_growth=statistics.median(t['normalized_growth'] for t, _ in samples),
            growth_alarms=sum(stage in r['growth'] for _, r in samples),
            slow_alarms=sum(stage in r['slow'] for _, r in samples),
            worst=worst(samples), worst_alarm=worst(alarms) if alarms else None)
    return result


def average(rows):
    """Average each metric, or None if any row lacks it. Never shrink the denominator."""
    return {key: None if any(row[key] is None for row in rows) else statistics.mean(row[key] for row in rows)
            for key in (rows[0] if rows else ())}


def recall(action):
    return {name: action.get(key) for name, key in CUMULATIVE.items()}


def score(row):
    """Score one case, or return None if it has no measurements or no labels."""
    if row['suite'] == 'agent':
        return recall(row['actions'][-1])
    ranks, labels = row.get('literal_ranks'), row['targets']
    if ranks is None or not labels:
        return None
    hits = len(ranks)
    return dict(hit=float(hits > 0), mrr=1 / ranks[0] if ranks else 0.0, precision=hits / max(row['ranked'], 1),
                recall=hits / labels, f1=2 * hits / (row['ranked'] + labels))


def ir_quality(rows):
    measured = [row for row in rows if row.get('literal_ranks') is not None]
    scored = [row for row in measured if row['targets']]
    return dict(cases=len(rows), scored=len(scored), unlabeled=len(measured) - len(scored),
                unmeasured=len(rows) - len(measured), labels=sum(row['targets'] for row in scored),
                more_labels_than_k=sum(row['targets'] > row['k'] for row in scored),
                **average([score(row) for row in scored]))


def agent_quality(rows):
    steps = []
    for i in range(max(len(row['actions']) for row in rows)):
        present = [row['actions'][i] for row in rows if i < len(row['actions'])]
        run = [action for action in present if action.get('issued', True)]
        hits = sum(action['first_relevant'] is not None for action in run)
        steps.append(dict(
            step=i + 1, modes=dict(Counter(action['mode'] for action in present)),
            absent=len(rows) - len(present), unavailable=len(present) - len(run), searches=len(run),
            hits=hits, misses=len(run) - hits, empty=sum(not action['files'] for action in run),
            per_search=average([{key: action[key] for key in ('precision', 'recall', 'f1')} for action in run]),
            cumulative=average([recall(row['actions'][min(i, len(row['actions']) - 1)]) for row in rows])))
    return dict(episodes=len(rows), file_labels=sum(row['targets'] for row in rows),
                issue=steps[0]['cumulative'], final=steps[-1]['cumulative'], steps=steps)


def section(rows):
    quality = agent_quality if rows[0]['suite'] == 'agent' else ir_quality
    timed = any(row['timings'] for row in rows)
    return dict(cases=len(rows), alarm_cases=sum(bool(r['growth'] or r['slow']) for r in rows) if timed else None,
                stages=stage_times(rows), quality=quality(rows))


def compare(rows, baseline):
    pairs = [(row, baseline[row['digest']]) for row in rows if row['digest'] in baseline]
    counts = Counter()
    stages, scores = defaultdict(list), []
    for row, old in pairs:
        changed = [key for key in IDENTITY if row[key] != old[key]]
        if changed:
            raise ValueError(f"same digest {row['digest']} with different {', '.join(changed)}")
        after, before = score(row), score(old)
        if gated(row) != gated(old) or after is None or before is None:
            counts['unscored'] += 1
        else:
            scores.append((after, before))
        if not row['timings'] or not old['timings']:
            counts['check_only'] += 1
        elif settings(row) != settings(old):
            counts['different_settings'] += 1
        else:
            counts['timed'] += 1
            times, olds = [{t['stage']: t['large_ns'] for t in r['timings']} for r in (row, old)]
            if times.keys() != olds.keys():
                raise ValueError(f"different stages for {row['digest']}")
            for stage, value in times.items():
                stages[stage].append((value / olds[stage], value, olds[stage], row))
    timing = {}
    for stage, values in stages.items():
        ratios = [ratio for ratio, *_ in values]
        ratio, value, old, row = max(values, key=lambda item: item[1] - item[2])
        timing[stage] = dict(cases=len(values), median_ratio=statistics.median(ratios), p95_ratio=p95(ratios),
                             slower=sum(r > 1 for r in ratios), faster=sum(r < 1 for r in ratios),
                             worst=describe(row, ratio=ratio, ns=value, baseline_ns=old))
    quality = {}
    for key in scores[0][0] if scores else ():
        # Older rows can lack one metric while still measuring the others.
        values = [(after[key], before[key]) for after, before in scores if None not in (after[key], before[key])]
        quality[key] = dict(cases=len(values), unmeasured=len(scores) - len(values), **(dict(
            current=statistics.mean(a for a, _ in values), baseline=statistics.mean(b for _, b in values),
            wins=sum(a > b for a, b in values), losses=sum(a < b for a, b in values)) if values else {}))
    return dict(matched=len(pairs), current_only=len(rows) - len(pairs), timed=counts['timed'],
                check_only=counts['check_only'], different_settings=counts['different_settings'],
                scored=len(scores), unscored=counts['unscored'], stages=timing, quality=quality)


def summarize(rows, baseline=None):
    groups = defaultdict(list)
    for row in rows.values():
        groups[tuple(settings(row).items())].append(row)
    runs = []
    for key, group in groups.items():
        run = dict(settings=dict(key), seeds=sorted({row['seed'] for row in group}), **section(group))
        for field in ('kind', 'language'):
            names = defaultdict(list)
            for row in group:
                names[row[field]].append(row)
            run[field] = {name: section(names[name]) for name in sorted(names)}
        if baseline is not None:
            run['comparison'] = compare(group, baseline)
        runs.append(run)
    report = dict(cases=len(rows), runs=runs)
    if baseline is not None:
        report['baseline_only'] = len(baseline.keys() - rows.keys())
    return report


def table(header, rows):
    rows = [[str(cell) for cell in row] for row in [header, *rows]]
    widths = [max(map(len, column)) for column in zip(*rows)]
    for row in rows:
        print('  ' + '  '.join(cell.ljust(w) if i == 0 else cell.rjust(w)
                               for i, (cell, w) in enumerate(zip(row, widths))).rstrip())


def us(ns):
    return f'{ns / 1000:,.1f}'


def num(value):
    return 'n/a' if value is None else f'{value:.3f}'


def cells(values, keys):
    return [num(values.get(key)) for key in keys]


def print_replay(case):
    print(f"    {case['replay']}")
    if '--replay' not in shlex.split(case['replay']):
        print('    No capture was saved. This regenerates the input, so confirm that the digest matches')


def print_timing(run):
    if run['settings']['check_only']:
        print('\nTiming: not measured (--check-only), so alarms are unknown')
        return
    print(f"\nTiming, us per case at the larger size. {run['alarm_cases']}/{run['cases']} cases have an alarm")
    table(['stage', 'cases', 'median', 'p95', 'max', 'median growth', 'growth alarms', 'slow alarms'],
          [[name, s['cases'], us(s['median_ns']), us(s['p95_ns']), us(s['max_ns']), f"{s['median_growth']:.2f}",
            s['growth_alarms'], s['slow_alarms']] for name, s in run['stages'].items()])
    worst = {name: s['worst_alarm'] for name, s in run['stages'].items() if s['worst_alarm']}
    label = 'Worst alarm'
    if not worst:
        label, name = 'Slowest', max(run['stages'], key=lambda name: run['stages'][name]['max_ns'])
        worst = {name: run['stages'][name]['worst']}
    for name, case in worst.items():
        print(f"  {label} in {name}: {us(case['ns'])} us, growth {case['growth']:.2f}, "
              f"{case['kind']}/{case['language']}, digest {case['digest']}")
        print_replay(case)


IR = ('hit', 'mrr', 'precision', 'recall', 'f1')


def print_quality(run):
    q, k = run['quality'], run['settings']['k']
    if run['settings']['suite'] == 'ir':
        print(f"\nLiteral-label proxy at {k}: {q['scored']}/{q['cases']} cases scored, {q['unlabeled']} have no "
              f"labeled file, {q['unmeasured']} have no recorded ranks")
        if q['scored']:
            print(f"  {q['labels']} file labels. {q['more_labels_than_k']} cases have more labels than k, "
                  'which caps their recall')
            table(['mean over scored cases', *IR], [['ranked', *cells(q, IR)]])
        return
    print(f"\n{'Availability-gated' if run['settings']['gated'] else 'Scripted upper bound'} cumulative recall, "
          f"mean over all {q['episodes']} episodes ({q['file_labels']} file labels)")
    if not run['settings']['gated']:
        print('  Every scripted search ran. Whether its query was available at that point was not recorded')
    print('  Searches come from a generated script, not a model. Passage credit uses excerpts of up to 21 lines '
          'for ranked\n  searches and matched lines otherwise. Line credit uses one selected line per result')
    names = list(CUMULATIVE)
    table(['', *names], [['issue search', *cells(q['issue'], names)], ['all searches', *cells(q['final'], names)]])
    print('  Hits and misses count issued searches by whether they returned a labeled file. Empty is part of '
          'misses.\n  P/R/F1 average issued searches only. Cumulative columns average all episodes')
    table(['step', 'mode', 'available', 'unavailable', 'absent', 'hits', 'misses', 'empty', 'P', 'R', 'F1', *names],
          [[s['step'], '/'.join(sorted(s['modes'])), s['searches'] if run['settings']['gated'] else 'unknown',
            s['unavailable'] if run['settings']['gated'] else 'unknown', s['absent'], s['hits'], s['misses'],
            s['empty'], *cells(s['per_search'], ('precision', 'recall', 'f1')), *cells(s['cumulative'], names)]
           for s in q['steps']])


def print_groups(run, field):
    timed, agent = not run['settings']['check_only'], run['settings']['suite'] == 'agent'
    keys = list(CUMULATIVE) if agent else list(IR)
    header = [{'kind': 'family'}.get(field, field), 'cases', *([] if agent else ['scored']), *keys]
    rows = []
    for name, group in run[field].items():
        quality = group['quality']
        row = [name, group['cases'], *([] if agent else [quality['scored']]),
               *cells(quality['final'] if agent else quality, keys)]
        if timed:
            stage, s = max(group['stages'].items(), key=lambda item: item[1]['p95_ns'])
            row += [group['alarm_cases'], stage, us(s['median_ns']), us(s['p95_ns'])]
        rows.append(row)
    print()
    table(header + (['alarm cases', 'slowest stage', 'median us', 'p95 us'] if timed else []), rows)


def print_comparison(c):
    print(f"\nBaseline: {c['matched']} identical inputs, {c['current_only']} without a baseline. Timing pairs: "
          f"{c['timed']} used, {c['check_only']} check-only, {c['different_settings']} with different settings. "
          f"Retrieval pairs: {c['scored']} scored, {c['unscored']} not comparable")
    if c['stages']:
        table(['current/baseline time', 'cases', 'median', 'p95', 'slower', 'faster'],
              [[name, s['cases'], f"{s['median_ratio']:.3f}", f"{s['p95_ratio']:.3f}", s['slower'], s['faster']]
               for name, s in c['stages'].items()])
        name, case = max(((name, s['worst']) for name, s in c['stages'].items()),
                         key=lambda item: item[1]['ns'] - item[1]['baseline_ns'])
        if case['ratio'] > 1:
            print(f"  Largest slowdown in {name}: {us(case['baseline_ns'])} to {us(case['ns'])} us "
                  f"({case['ratio']:.3f}x), {case['kind']}/{case['language']}, digest {case['digest']}")
            print_replay(case)
    if c['quality']:
        table(['paired retrieval', 'cases', 'unmeasured', 'baseline', 'current', 'wins', 'losses'],
              [[name, q['cases'], q['unmeasured'], *cells(q, ('baseline', 'current')), q.get('wins', 'n/a'),
                q.get('losses', 'n/a')] for name, q in c['quality'].items()])


def print_report(report):
    print(f"{report['cases']} completed cases. Completion: {report['completion']}")
    for run in report['runs']:
        s = run['settings']
        print(f"\n== {s['suite']}: {run['cases']} cases, {s['mode']} index, k={s['k']}, "
              f"{s['bytes'][0]} to {s['bytes'][1]} bytes{', deep' if s['deep'] else ''}, "
              f"seeds {', '.join(map(str, run['seeds']))}")
        if not s['check_only']:
            print(f"   {s['samples']} samples, growth factor {s['factor']}, floor {s['floor_us']} us, "
                  f"slow limit {str(s['slow_us']) + ' us' if s['slow_us'] else 'disabled'}")
        print_quality(run)
        print_timing(run)
        print_groups(run, 'kind')
        print_groups(run, 'language')
        if 'comparison' in run:
            print_comparison(run['comparison'])
    if 'baseline_only' in report:
        print(f"\n{report['baseline_only']} baseline inputs are absent from the current run")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('result', type=Path, help='perf_fuzz stdout')
    parser.add_argument('--baseline', type=Path, help='earlier stdout, matched by input digest')
    parser.add_argument('--log', action='append', type=Path, default=[],
                        help='perf_fuzz stderr for result, repeat once per concatenated shard')
    parser.add_argument('--json', action='store_true', help='print every stage of every family and language')
    args = parser.parse_args()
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
