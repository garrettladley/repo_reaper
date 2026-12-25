"""Aggregate checked perf_fuzz rows and pair runs on identical inputs."""

import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import NamedTuple, TypedDict

from benchmarks.common.metrics import means
from benchmarks.generated.fuzz_rows import FuzzRow, FuzzRows, Settings, Timing, has_alarm, recall, replay, settings

MaybeScores = dict[str, float | None]


class Case(TypedDict):
    """An input worth inspecting and the command that reproduces it."""

    id: int
    kind: str
    language: str
    digest: str
    replay: str


class SlowCase(Case):
    ns: int
    growth: float


class SlowerCase(Case):
    ratio: float
    ns: int
    baseline_ns: int


class StageTimes(TypedDict):
    cases: int
    median_ns: float
    p95_ns: float
    max_ns: int
    median_growth: float
    growth_alarms: int
    slow_alarms: int
    worst: SlowCase
    worst_alarm: SlowCase | None


class RequiredIrQuality(TypedDict):
    cases: int
    scored: int
    unlabeled: int
    unmeasured: int
    labels: int
    more_labels_than_k: int


class IrQuality(RequiredIrQuality, total=False, closed=True):
    """The means are present when at least one case is scored."""

    hit: float
    mrr: float
    precision: float
    recall: float
    f1: float


class Step(TypedDict):
    step: int
    modes: dict[str, int]
    absent: int
    unavailable: int
    searches: int
    hits: int
    misses: int
    empty: int
    per_search: MaybeScores
    cumulative: MaybeScores


class AgentQuality(TypedDict, closed=True):
    episodes: int
    file_labels: int
    issue: MaybeScores
    final: MaybeScores
    steps: list[Step]


class Section(TypedDict):
    cases: int
    alarm_cases: int | None
    stages: dict[str, StageTimes]
    quality: IrQuality | AgentQuality


class StageChange(TypedDict):
    cases: int
    median_ratio: float
    p95_ratio: float
    slower: int
    faster: int
    worst: SlowerCase


class RequiredQualityChange(TypedDict):
    cases: int
    unmeasured: int


class QualityChange(RequiredQualityChange, total=False):
    current: float
    baseline: float
    wins: int
    losses: int


class Comparison(TypedDict):
    matched: int
    current_only: int
    timed: int
    check_only: int
    different_settings: int
    scored: int
    unscored: int
    stages: dict[str, StageChange]
    quality: dict[str, QualityChange]


class RequiredRun(Section):
    settings: Settings
    seeds: list[int]
    kind: dict[str, Section]
    language: dict[str, Section]


class Run(RequiredRun, total=False):
    comparison: Comparison


class RequiredReport(TypedDict):
    cases: int
    runs: list[Run]


class Report(RequiredReport, total=False):
    baseline_only: int
    completion: str
    problems: list[str]


def p95(values: Sequence[float]) -> float:
    return sorted(values)[(95 * len(values) + 99) // 100 - 1]  # nearest rank


def describe(row: FuzzRow) -> Case:
    return Case(id=row['id'], kind=row['kind'], language=row['language'], digest=row['digest'], replay=replay(row))


def slowest(samples: Sequence[tuple[Timing, FuzzRow]]) -> SlowCase:
    timing, row = max(samples, key=lambda item: item[0]['large_ns'])
    return SlowCase(**describe(row), ns=timing['large_ns'], growth=timing['normalized_growth'])


def stage_times(rows: Sequence[FuzzRow]) -> dict[str, StageTimes]:
    stages: defaultdict[str, list[tuple[Timing, FuzzRow]]] = defaultdict(list)
    for row in rows:
        for timing in row['timings']:
            stages[timing['stage']].append((timing, row))
    result = {}
    for stage, samples in stages.items():
        times = [timing['large_ns'] for timing, _ in samples]
        alarms = [(timing, row) for timing, row in samples if stage in row['growth'] or stage in row['slow']]
        result[stage] = StageTimes(
            cases=len(samples),
            median_ns=statistics.median(times),
            p95_ns=p95(times),
            max_ns=max(times),
            median_growth=statistics.median(timing['normalized_growth'] for timing, _ in samples),
            growth_alarms=sum(stage in row['growth'] for _, row in samples),
            slow_alarms=sum(stage in row['slow'] for _, row in samples),
            worst=slowest(samples),
            worst_alarm=slowest(alarms) if alarms else None,
        )
    return result


def average(rows: Sequence[MaybeScores]) -> MaybeScores:
    """Average each metric, or None if any row lacks it. Never shrink the denominator."""
    result: MaybeScores = {}
    for key in rows[0] if rows else ():
        values = [value for row in rows if (value := row[key]) is not None]
        result[key] = statistics.mean(values) if len(values) == len(rows) else None
    return result


def ir_scores(row: FuzzRow) -> dict[str, float] | None:
    """Return None if the case has no measurements or no labels."""
    ranks, labels = row.get('literal_ranks'), row['targets']
    if ranks is None or not labels:
        return None
    hits = len(ranks)
    return {
        'hit': float(hits > 0),
        'mrr': 1 / ranks[0] if ranks else 0.0,
        'precision': hits / max(row['ranked'], 1),
        'recall': hits / labels,
        'f1': 2 * hits / (row['ranked'] + labels),
    }


def score(row: FuzzRow) -> MaybeScores | None:
    if row['suite'] == 'agent':
        return recall(row['actions'][-1])
    scores = ir_scores(row)
    return None if scores is None else {**scores}


def ir_quality(rows: Sequence[FuzzRow]) -> IrQuality:
    measured = [row for row in rows if row.get('literal_ranks') is not None]
    scored = [row for row in measured if row['targets']]
    quality = IrQuality(
        cases=len(rows),
        scored=len(scored),
        unlabeled=len(measured) - len(scored),
        unmeasured=len(rows) - len(measured),
        labels=sum(row['targets'] for row in scored),
        more_labels_than_k=sum(row['targets'] > row['k'] for row in scored),
    )
    if scored:
        mean = means([scores for row in scored if (scores := ir_scores(row)) is not None])
        quality.update(
            {
                'hit': mean['hit'],
                'mrr': mean['mrr'],
                'precision': mean['precision'],
                'recall': mean['recall'],
                'f1': mean['f1'],
            }
        )
    return quality


def agent_quality(rows: Sequence[FuzzRow]) -> AgentQuality:
    steps = []
    for i in range(max(len(row['actions']) for row in rows)):
        present = [row['actions'][i] for row in rows if i < len(row['actions'])]
        issued = [action for action in present if action.get('issued', True)]
        hits = sum(action['first_relevant'] is not None for action in issued)
        steps.append(
            Step(
                step=i + 1,
                modes=dict(Counter(action['mode'] for action in present)),
                absent=len(rows) - len(present),
                unavailable=len(present) - len(issued),
                searches=len(issued),
                hits=hits,
                misses=len(issued) - hits,
                empty=sum(not action['files'] for action in issued),
                per_search=average(
                    [
                        {'precision': action['precision'], 'recall': action['recall'], 'f1': action['f1']}
                        for action in issued
                    ]
                ),
                cumulative=average([recall(row['actions'][min(i, len(row['actions']) - 1)]) for row in rows]),
            )
        )
    return AgentQuality(
        episodes=len(rows),
        file_labels=sum(row['targets'] for row in rows),
        issue=steps[0]['cumulative'],
        final=steps[-1]['cumulative'],
        steps=steps,
    )


def section(rows: Sequence[FuzzRow]) -> Section:
    timed = any(row['timings'] for row in rows)
    return Section(
        cases=len(rows),
        alarm_cases=sum(map(has_alarm, rows)) if timed else None,
        stages=stage_times(rows),
        quality=agent_quality(rows) if rows[0]['suite'] == 'agent' else ir_quality(rows),
    )


def identity(row: FuzzRow) -> dict[str, object]:
    """Properties of the input that a digest must determine."""
    return {
        'suite': row['suite'],
        'seed': row['seed'],
        'id': row['id'],
        'kind': row['kind'],
        'language': row['language'],
        'bytes': row['bytes'],
        'files': row['files'],
        'targets': row['targets'],
        'mode': row['mode'],
        'k': row['k'],
        'query_bytes': row['query_bytes'],
        'pattern_bytes': row['pattern_bytes'],
        'regex_hits': row['regex_hits'],
    }


class StagePair(NamedTuple):
    row: FuzzRow
    ns: int
    baseline_ns: int

    @property
    def ratio(self) -> float:
        return self.ns / self.baseline_ns


def stage_change(pairs: Sequence[StagePair]) -> StageChange:
    ratios = [pair.ratio for pair in pairs]
    worst = max(pairs, key=lambda pair: pair.ns - pair.baseline_ns)
    return StageChange(
        cases=len(pairs),
        median_ratio=statistics.median(ratios),
        p95_ratio=p95(ratios),
        slower=sum(ratio > 1 for ratio in ratios),
        faster=sum(ratio < 1 for ratio in ratios),
        worst=SlowerCase(**describe(worst.row), ratio=worst.ratio, ns=worst.ns, baseline_ns=worst.baseline_ns),
    )


def quality_change(pairs: Sequence[tuple[float | None, float | None]]) -> QualityChange:
    """Older rows can lack one metric while still measuring the others."""
    values = [(after, before) for after, before in pairs if after is not None and before is not None]
    change = QualityChange(cases=len(values), unmeasured=len(pairs) - len(values))
    if values:
        change.update(
            {
                'current': statistics.mean(after for after, _ in values),
                'baseline': statistics.mean(before for _, before in values),
                'wins': sum(after > before for after, before in values),
                'losses': sum(after < before for after, before in values),
            }
        )
    return change


def compare(rows: Sequence[FuzzRow], baseline: FuzzRows) -> Comparison:
    pairs = [(row, baseline[row['digest']]) for row in rows if row['digest'] in baseline]
    counts: Counter[str] = Counter()
    stages: defaultdict[str, list[StagePair]] = defaultdict(list)
    scores = []
    for row, old in pairs:
        current, previous = identity(row), identity(old)
        changed = [key for key in current if current[key] != previous[key]]
        if changed:
            raise ValueError(f'same digest {row["digest"]} with different {", ".join(changed)}')
        after, before = score(row), score(old)
        if settings(row)['gated'] == settings(old)['gated'] and after is not None and before is not None:
            scores.append((after, before))
        if not row['timings'] or not old['timings']:
            counts['check_only'] += 1
        elif settings(row) != settings(old):
            counts['different_settings'] += 1
        else:
            counts['timed'] += 1
            times, olds = [{t['stage']: t['large_ns'] for t in r['timings']} for r in (row, old)]
            if times.keys() != olds.keys():
                raise ValueError(f'different stages for {row["digest"]}')
            for stage, ns in times.items():
                stages[stage].append(StagePair(row, ns, olds[stage]))
    keys = scores[0][0] if scores else ()
    return Comparison(
        matched=len(pairs),
        current_only=len(rows) - len(pairs),
        timed=counts['timed'],
        check_only=counts['check_only'],
        different_settings=counts['different_settings'],
        scored=len(scores),
        unscored=len(pairs) - len(scores),
        stages={stage: stage_change(group) for stage, group in stages.items()},
        quality={key: quality_change([(after[key], before[key]) for after, before in scores]) for key in keys},
    )


def grouped(rows: Sequence[FuzzRow], names: Sequence[str]) -> dict[str, Section]:
    groups = defaultdict(list)
    for row, name in zip(rows, names, strict=True):
        groups[name].append(row)
    return {name: section(groups[name]) for name in sorted(groups)}


def summarize(rows: FuzzRows, baseline: FuzzRows | None = None) -> Report:
    """Report each combination of settings separately."""
    groups = defaultdict(list)
    for row in rows.values():
        groups[tuple(settings(row).items())].append(row)
    runs = []
    for group in groups.values():
        overall = section(group)
        run = Run(
            settings=settings(group[0]),
            seeds=sorted({row['seed'] for row in group}),
            cases=overall['cases'],
            alarm_cases=overall['alarm_cases'],
            stages=overall['stages'],
            quality=overall['quality'],
            kind=grouped(group, [row['kind'] for row in group]),
            language=grouped(group, [row['language'] for row in group]),
        )
        if baseline is not None:
            run['comparison'] = compare(group, baseline)
        runs.append(run)
    report = Report(cases=len(rows), runs=runs)
    if baseline is not None:
        report['baseline_only'] = len(baseline.keys() - rows.keys())
    return report
