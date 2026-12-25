import json
import shlex
from pathlib import Path

import pytest
from rich.text import Text
from typer.testing import CliRunner

from benchmarks.common.data import decode
from benchmarks.generated import fuzz_report, fuzz_rows
from benchmarks.generated.fuzz_rows import FuzzRow
from benchmarks.generated.fuzz_summary import AgentQuality, IrQuality, Run, summarize

Fields = dict[str, object]


def timing(stage: str = 'rank', ns: int = 1000, growth: float = 1.0) -> Fields:
    return {
        'stage': stage,
        'small_units': 1,
        'large_units': 4,
        'small_ns': 250,
        'large_ns': ns,
        'normalized_growth': growth,
        'votes': 0,
        'flagged': False,
    }


def case(digest: str, suite: str = 'ir', **changes: object) -> Fields:
    row: Fields = {
        'suite': suite,
        'seed': 7,
        'id': 3,
        'kind': 'phrase',
        'language': 'rust',
        'bytes': [1024, 4096],
        'files': 8,
        'query_bytes': 9,
        'pattern_bytes': 9,
        'targets': 2,
        'ranked': 4,
        'regex_hits': 2,
        'mode': 'Lexical',
        'k': 10,
        'deep': False,
        'literal_ranks': [2] if suite == 'ir' else None,
        'actions': [],
        'samples': 3,
        'timings': [timing()],
        'factor': 2,
        'floor_us': 100,
        'slow_us': 10000,
        'growth': [],
        'slow': [],
        'digest': digest,
    }
    return {**row, **changes}


def action(
    cumulative: tuple[float, float, float], issued: bool = True, first: int | None = 1, files: int = 2
) -> Fields:
    file, passage, line = cumulative
    hit = first is not None
    return {
        'mode': 'literal',
        'issued': issued,
        'files': files,
        'first_relevant': first,
        'precision': 0.5 * hit,
        'recall': 0.5 * hit,
        'f1': 0.5 * hit,
        'cumulative_recall': file,
        'cumulative_span_recall': passage,
        'cumulative_focus_recall': line,
        'distinct_files_seen': files,
    }


def checked(row: Fields) -> FuzzRow:
    result = decode(FuzzRow, row)
    fuzz_rows.validate(result)
    return result


def index(*rows: Fields) -> dict[str, FuzzRow]:
    return {row.digest: row for row in map(checked, rows)}


def only_run(rows: list[Fields], baseline: list[Fields] | None = None) -> Run:
    (run,) = summarize(index(*rows), None if baseline is None else index(*baseline)).runs
    return run


def ir_quality(run: Run) -> IrQuality:
    quality = run.quality
    assert isinstance(quality, IrQuality)
    return quality


def agent_quality(run: Run) -> AgentQuality:
    quality = run.quality
    assert isinstance(quality, AgentQuality)
    return quality


def write(root: Path, name: str, *rows: Fields) -> Path:
    path = root / name
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return path


def run_main(*args: object) -> tuple[str, str]:
    """Return stdout and stderr, which is empty unless the command failed."""
    result = CliRunner().invoke(fuzz_report.app, [str(arg) for arg in args])
    assert result.exit_code == (1 if result.stderr else 0), result.stderr
    assert '\x1b[' not in result.stdout
    return result.stdout, result.stderr


def test_timings_and_alarms_by_stage_and_group() -> None:
    rows = [case(str(i), id=i, timings=[timing(ns=i * 1000)]) for i in range(1, 21)]
    rows[9].update(kind='nested', growth=['rank'], capture='out dir/9.json')
    run = only_run(rows)
    rank = run.stages['rank']
    assert (rank.cases, rank.median_ns, rank.p95_ns, rank.max_ns) == (20, 10500, 19000, 20000)
    assert (rank.growth_alarms, rank.slow_alarms, run.alarm_cases) == (1, 0, 1)
    assert rank.worst.id == 20
    assert (rank.worst_alarm or rank.worst).id == 10
    assert run.kind['nested'].alarm_cases == 1
    assert run.kind['phrase'].alarm_cases == 0
    assert run.language['rust'].cases == 20


def test_replay_uses_capture_or_regenerates_with_the_same_settings() -> None:
    words = shlex.split(fuzz_rows.replay(checked(case('a', capture='out dir/a.json', slow_us=0))))
    assert words[words.index('--replay') + 1] == 'out dir/a.json'
    assert words[words.index('--slow-us') + 1] == '0'
    assert '--seed' not in words
    old = case('b', mode='Ranked', timings=[timing('build')])
    del old['deep']
    command = fuzz_rows.replay(checked(old))
    assert '--suite ir --seed 7 --start 3 --cases 1 --small 1024 --large 4096 --top-n 10 --fields' in command
    assert command.endswith(' --deep')


def test_literal_scores_keep_misses_and_report_unscored_cases() -> None:
    old = case('old')
    del old['literal_ranks']
    quality = ir_quality(
        only_run(
            [case('hit'), case('miss', ranked=0, literal_ranks=[]), case('none', targets=0, literal_ranks=[]), old]
        )
    )
    assert (quality.cases, quality.scored, quality.unlabeled, quality.unmeasured) == (4, 2, 1, 1)
    assert [quality.hit, quality.mrr, quality.precision, quality.recall, quality.f1] == [0.5, 0.25, 0.125, 0.25, 1 / 6]


UNAVAILABLE = action((0, 0, 0), issued=False, first=None, files=0)


def test_unavailable_searches_are_neither_hits_nor_misses() -> None:
    rows = [
        case('a', 'agent', actions=[action((0.5, 0.5, 0)), action((1, 1, 0.5))]),
        case('b', 'agent', actions=[action((0, 0, 0), first=None), UNAVAILABLE]),
    ]
    quality = agent_quality(only_run(rows))
    first, last = quality.steps
    assert (first.searches, first.hits, first.misses, first.empty) == (2, 1, 1, 0)
    assert (last.searches, last.unavailable, last.hits, last.misses) == (1, 1, 1, 0)
    assert last.per_search['precision'] == 0.5
    assert quality.issue == {'file': 0.25, 'passage': 0.25, 'line': 0}
    assert quality.final == {'file': 0.5, 'passage': 0.5, 'line': 0.25}


@pytest.mark.parametrize('credit', [{'files': 1}, {'first_relevant': 1}, {'cumulative_recall': 1}])
def test_unavailable_searches_earn_no_credit(credit: Fields) -> None:
    row = case('b', 'agent', actions=[action((0, 0, 0), first=None), {**UNAVAILABLE, **credit}])
    with pytest.raises(ValueError, match='not issued'):
        checked(row)


def test_shorter_episodes_stay_in_the_denominator() -> None:
    quality = agent_quality(
        only_run(
            [
                case('a', 'agent', actions=[action((0, 0, 0)), action((1, 1, 1))]),
                case('b', 'agent', actions=[action((0, 0, 0))]),
            ]
        )
    )
    assert quality.steps[1].absent == 1
    assert quality.final['file'] == 0.5


def test_scripted_upper_bound_is_a_separate_run(tmp_path: Path) -> None:
    old = action((1, 1, 0))
    del old['issued'], old['cumulative_focus_recall']
    rows = [case('new', 'agent', actions=[action((0, 0, 0), first=None)]), case('old', 'agent', actions=[old])]
    runs = summarize(index(*rows)).runs
    assert [(run.settings.gated, agent_quality(run).final) for run in runs] == [
        (True, {'file': 0, 'passage': 0, 'line': 0}),
        (False, {'file': 1, 'passage': 1, 'line': None}),
    ]
    output, error = run_main(write(tmp_path, 'runs', *rows))
    assert error == ''
    assert 'Availability-gated cumulative recall' in output
    assert 'Scripted upper bound cumulative recall' in output


def test_check_only_has_unknown_alarms(tmp_path: Path) -> None:
    row = case('a', timings=[])
    run = only_run([row])
    assert run.alarm_cases is None
    assert run.stages == {}
    assert ir_quality(run).hit == 1
    output, _ = run_main(write(tmp_path, 'check', row))
    assert 'not measured (--check-only)' in output
    assert 'alarm cases' not in output


def test_baseline_compares_only_identical_inputs_and_settings() -> None:
    rows = [case('same', timings=[timing(ns=3000)], literal_ranks=[1]), case('new'), case('samples')]
    baseline = [case('same'), case('samples', samples=5), case('gone')]
    report = summarize(index(*rows), index(*baseline))
    change = report.runs[0].comparison
    assert change is not None
    assert report.baseline_only == 1
    assert (change.matched, change.current_only, change.timed, change.different_settings, change.scored) == (
        2,
        1,
        1,
        1,
        2,
    )
    assert change.stages['rank'].median_ratio == 3
    assert (change.quality['mrr'].wins, change.quality['mrr'].losses) == (1, 0)
    untimed = only_run([case('same', timings=[])], baseline).comparison
    assert untimed is not None
    assert (untimed.check_only, untimed.stages, untimed.scored) == (1, {}, 1)
    with pytest.raises(ValueError, match='different targets'):
        only_run([case('same', targets=3)], baseline)
    with pytest.raises(ValueError, match='different stages'):
        only_run([case('same', timings=[timing('plan')])], baseline)


def test_malformed_and_duplicate_rows_are_rejected_with_their_line(tmp_path: Path) -> None:
    path = write(tmp_path, 'runs', case('a'), case('a'))
    with pytest.raises(ValueError, match='runs:2: duplicate input a'):
        fuzz_rows.load(path)
    path.write_text(json.dumps(case('a')) + '\n{"suite":')
    with pytest.raises(ValueError, match='runs:2: '):
        fuzz_rows.load(path)


@pytest.mark.parametrize(
    'changes',
    [{'suite': 'agent'}, {'literal_ranks': [2, 1]}, {'literal_ranks': [5]}, {'timings': [], 'slow': ['rank']}],
)
def test_invalid_rows_are_rejected(changes: Fields) -> None:
    with pytest.raises(ValueError):
        checked({**case('a'), **changes})


def test_log_exposes_failures_and_lost_rows(tmp_path: Path) -> None:
    path, log = write(tmp_path, 'runs', case('a')), tmp_path / 'log'
    output, error = run_main(path)
    assert 'Completion: unverified' in output
    assert 'confirm that the digest matches' in output
    assert error == ''
    log.write_text('1 pairs checked, 0 timing candidates in 0.1 s\n')
    output, error = run_main(path, '--log', log, '--json')
    assert json.loads(output)['completion'] == 'verified'
    assert error == ''
    log.write_text('2 pairs checked, 0 timing candidates in 0.1 s\n')
    assert 'logs report 2 cases' in run_main(path, '--log', log)[1]
    log.write_text('Error: seed 7 case 4 failed, replay with --replay out/x.json\n')
    for result in (path, write(tmp_path, 'empty')):
        output, error = run_main(result, '--log', log)
        assert 'Completion: FAILED' in output
        assert 'case 4 failed, replay with --replay out/x.json' in error


def test_help_and_usage_errors() -> None:
    result = CliRunner().invoke(fuzz_report.app, ['--help'])
    assert result.exit_code == 0
    help_text = Text.from_ansi(result.stdout).plain
    assert '--baseline' in help_text
    assert '--log' in help_text
    assert CliRunner().invoke(fuzz_report.app, []).exit_code == 2
