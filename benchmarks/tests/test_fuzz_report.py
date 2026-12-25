import contextlib
import io
import json
import shlex
import tempfile
import unittest
from pathlib import Path
from typing import override
from unittest import mock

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
    return {row['digest']: row for row in map(checked, rows)}


def only_run(rows: list[Fields], baseline: list[Fields] | None = None) -> Run:
    (run,) = summarize(index(*rows), None if baseline is None else index(*baseline))['runs']
    return run


def ir_quality(run: Run) -> IrQuality:
    quality = run['quality']
    assert 'episodes' not in quality
    return quality


def agent_quality(run: Run) -> AgentQuality:
    quality = run['quality']
    assert 'episodes' in quality
    return quality


class FuzzReportTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write(self, name: str, *rows: Fields) -> Path:
        path = self.root / name
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        return path

    def run_main(self, *args: object) -> tuple[str, str]:
        """Return stdout and the error passed to sys.exit, if any."""
        output = io.StringIO()
        with mock.patch('sys.argv', ['fuzz_report', *map(str, args)]), contextlib.redirect_stdout(output):
            try:
                fuzz_report.main()
                error = ''
            except SystemExit as stopped:
                error = str(stopped.code)
        return output.getvalue(), error

    def test_timings_and_alarms_by_stage_and_group(self) -> None:
        rows = [case(str(i), id=i, timings=[timing(ns=i * 1000)]) for i in range(1, 21)]
        rows[9].update(kind='nested', growth=['rank'], capture='out dir/9.json')
        run = only_run(rows)
        rank = run['stages']['rank']
        self.assertEqual((rank['cases'], rank['median_ns'], rank['p95_ns'], rank['max_ns']), (20, 10500, 19000, 20000))
        self.assertEqual((rank['growth_alarms'], rank['slow_alarms'], run['alarm_cases']), (1, 0, 1))
        self.assertEqual(rank['worst']['id'], 20)
        self.assertEqual((rank['worst_alarm'] or rank['worst'])['id'], 10)
        self.assertEqual(run['kind']['nested']['alarm_cases'], 1)
        self.assertEqual(run['kind']['phrase']['alarm_cases'], 0)
        self.assertEqual(run['language']['rust']['cases'], 20)

    def test_replay_uses_capture_or_regenerates_with_the_same_settings(self) -> None:
        words = shlex.split(fuzz_rows.replay(checked(case('a', capture='out dir/a.json', slow_us=0))))
        self.assertEqual(words[words.index('--replay') + 1], 'out dir/a.json')
        self.assertEqual(words[words.index('--slow-us') + 1], '0')
        self.assertNotIn('--seed', words)
        old = case('b', mode='Ranked', timings=[timing('build')])
        del old['deep']
        command = fuzz_rows.replay(checked(old))
        self.assertIn('--suite ir --seed 7 --start 3 --cases 1 --small 1024 --large 4096 --top-n 10 --fields', command)
        self.assertTrue(command.endswith(' --deep'))

    def test_literal_scores_keep_misses_and_report_unscored_cases(self) -> None:
        old = case('old')
        del old['literal_ranks']
        quality = ir_quality(
            only_run(
                [case('hit'), case('miss', ranked=0, literal_ranks=[]), case('none', targets=0, literal_ranks=[]), old]
            )
        )
        self.assertEqual(
            (quality['cases'], quality['scored'], quality['unlabeled'], quality['unmeasured']), (4, 2, 1, 1)
        )
        self.assertEqual(
            [quality['hit'], quality['mrr'], quality['precision'], quality['recall'], quality['f1']],
            [0.5, 0.25, 0.125, 0.25, 1 / 6],
        )

    def test_unavailable_searches_are_neither_hits_nor_misses(self) -> None:
        unavailable = action((0, 0, 0), issued=False, first=None, files=0)
        rows = [
            case('a', 'agent', actions=[action((0.5, 0.5, 0)), action((1, 1, 0.5))]),
            case('b', 'agent', actions=[action((0, 0, 0), first=None), unavailable]),
        ]
        quality = agent_quality(only_run(rows))
        first, last = quality['steps']
        self.assertEqual((first['searches'], first['hits'], first['misses'], first['empty']), (2, 1, 1, 0))
        self.assertEqual((last['searches'], last['unavailable'], last['hits'], last['misses']), (1, 1, 1, 0))
        self.assertEqual(last['per_search']['precision'], 0.5)
        self.assertEqual(quality['issue'], {'file': 0.25, 'passage': 0.25, 'line': 0})
        self.assertEqual(quality['final'], {'file': 0.5, 'passage': 0.5, 'line': 0.25})
        for credit in ({'files': 1}, {'first_relevant': 1}, {'cumulative_recall': 1}):
            row = case('b', 'agent', actions=[action((0, 0, 0), first=None), {**unavailable, **credit}])
            with self.subTest(credit), self.assertRaisesRegex(ValueError, 'not issued'):
                checked(row)

    def test_shorter_episodes_stay_in_the_denominator(self) -> None:
        quality = agent_quality(
            only_run(
                [
                    case('a', 'agent', actions=[action((0, 0, 0)), action((1, 1, 1))]),
                    case('b', 'agent', actions=[action((0, 0, 0))]),
                ]
            )
        )
        self.assertEqual(quality['steps'][1]['absent'], 1)
        self.assertEqual(quality['final']['file'], 0.5)

    def test_scripted_upper_bound_is_a_separate_run(self) -> None:
        old = action((1, 1, 0))
        del old['issued'], old['cumulative_focus_recall']
        rows = [case('new', 'agent', actions=[action((0, 0, 0), first=None)]), case('old', 'agent', actions=[old])]
        runs = summarize(index(*rows))['runs']
        self.assertEqual(
            [(run['settings']['gated'], agent_quality(run)['final']) for run in runs],
            [(True, {'file': 0, 'passage': 0, 'line': 0}), (False, {'file': 1, 'passage': 1, 'line': None})],
        )
        output, error = self.run_main(self.write('runs', *rows))
        self.assertEqual(error, '')
        self.assertIn('Availability-gated cumulative recall', output)
        self.assertIn('Scripted upper bound cumulative recall', output)

    def test_check_only_has_unknown_alarms(self) -> None:
        row = case('a', timings=[])
        run = only_run([row])
        self.assertIsNone(run['alarm_cases'])
        self.assertEqual(run['stages'], {})
        self.assertEqual(ir_quality(run)['hit'], 1)
        output, _ = self.run_main(self.write('check', row))
        self.assertIn('not measured (--check-only)', output)
        self.assertNotIn('alarm cases', output)

    def test_baseline_compares_only_identical_inputs_and_settings(self) -> None:
        rows = [case('same', timings=[timing(ns=3000)], literal_ranks=[1]), case('new'), case('samples')]
        baseline = [case('same'), case('samples', samples=5), case('gone')]
        report = summarize(index(*rows), index(*baseline))
        change = report['runs'][0]['comparison']
        self.assertEqual(report['baseline_only'], 1)
        self.assertEqual(
            (
                change['matched'],
                change['current_only'],
                change['timed'],
                change['different_settings'],
                change['scored'],
            ),
            (2, 1, 1, 1, 2),
        )
        self.assertEqual(change['stages']['rank']['median_ratio'], 3)
        self.assertEqual((change['quality']['mrr']['wins'], change['quality']['mrr']['losses']), (1, 0))
        untimed = only_run([case('same', timings=[])], baseline)['comparison']
        self.assertEqual((untimed['check_only'], untimed['stages'], untimed['scored']), (1, {}, 1))
        with self.assertRaisesRegex(ValueError, 'different targets'):
            only_run([case('same', targets=3)], baseline)
        with self.assertRaisesRegex(ValueError, 'different stages'):
            only_run([case('same', timings=[timing('plan')])], baseline)

    def test_malformed_and_duplicate_rows_are_rejected_with_their_line(self) -> None:
        path = self.write('runs', case('a'), case('a'))
        with self.assertRaisesRegex(ValueError, 'runs:2: duplicate input a'):
            fuzz_rows.load(path)
        path.write_text(json.dumps(case('a')) + '\n{"suite":')
        with self.assertRaisesRegex(ValueError, 'runs:2: '):
            fuzz_rows.load(path)
        invalid: list[Fields] = [
            {'suite': 'agent'},
            {'literal_ranks': [2, 1]},
            {'literal_ranks': [5]},
            {'timings': [], 'slow': ['rank']},
        ]
        for changes in invalid:
            with self.subTest(changes), self.assertRaises(ValueError):
                checked({**case('a'), **changes})

    def test_log_exposes_failures_and_lost_rows(self) -> None:
        path, log = self.write('runs', case('a')), self.root / 'log'
        output, error = self.run_main(path)
        self.assertIn('Completion: unverified', output)
        self.assertIn('confirm that the digest matches', output)
        self.assertEqual(error, '')
        log.write_text('1 pairs checked, 0 timing candidates in 0.1 s\n')
        output, error = self.run_main(path, '--log', log, '--json')
        self.assertEqual(json.loads(output)['completion'], 'verified')
        self.assertEqual(error, '')
        log.write_text('2 pairs checked, 0 timing candidates in 0.1 s\n')
        self.assertIn('logs report 2 cases', self.run_main(path, '--log', log)[1])
        log.write_text('Error: seed 7 case 4 failed, replay with --replay out/x.json\n')
        for result in (path, self.write('empty')):
            output, error = self.run_main(result, '--log', log)
            self.assertIn('Completion: FAILED', output)
            self.assertIn('case 4 failed, replay with --replay out/x.json', error)
