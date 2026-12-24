import contextlib
import copy
import io
import json
from pathlib import Path
import shlex
import tempfile
import unittest
from unittest import mock

import report_fuzz


def timing(stage='rank', ns=1000, growth=1.0):
    return dict(stage=stage, small_units=1, large_units=4, small_ns=250, large_ns=ns, normalized_growth=growth,
                votes=0, flagged=False)


def case(digest, suite='ir', **changes):
    return dict(dict(suite=suite, seed=7, id=3, kind='phrase', language='rust', bytes=[1024, 4096], files=8,
                     query_bytes=9, pattern_bytes=9, targets=2, ranked=4, regex_hits=2, mode='Lexical', k=10,
                     deep=False, literal_ranks=[2] if suite == 'ir' else None, actions=[], samples=3,
                     timings=[timing()], factor=2, floor_us=100, slow_us=10000, growth=[], slow=[],
                     digest=digest), **changes)


def action(cumulative, issued=True, first=1, files=2, **changes):
    file, passage, line = cumulative
    hit = first is not None
    return dict(dict(mode='literal', issued=issued, files=files, first_relevant=first, precision=.5 * hit,
                     recall=.5 * hit, f1=.5 * hit, cumulative_recall=file, cumulative_span_recall=passage,
                     cumulative_focus_recall=line, distinct_files_seen=files), **changes)


def index(*rows):
    for row in rows:
        report_fuzz.validate(row)
    return {row['digest']: row for row in rows}


def only_run(rows, baseline=None):
    run, = report_fuzz.summarize(index(*rows), None if baseline is None else index(*baseline))['runs']
    return run


class FuzzReportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write(self, name, *rows):
        path = self.root / name
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        return path

    def run_main(self, *args):
        output = io.StringIO()
        with mock.patch('sys.argv', ['report_fuzz.py', *map(str, args)]), contextlib.redirect_stdout(output):
            try:
                report_fuzz.main()
                error = None
            except SystemExit as stopped:
                error = stopped.code
        return output.getvalue(), error

    def test_timings_and_alarms_by_stage_and_group(self):
        rows = [case(str(i), id=i, timings=[timing(ns=i * 1000)]) for i in range(1, 21)]
        rows[9].update(kind='nested', growth=['rank'], capture='out dir/9.json')
        run = only_run(rows)
        rank = run['stages']['rank']
        self.assertEqual((rank['cases'], rank['median_ns'], rank['p95_ns'], rank['max_ns']),
                         (20, 10500, 19000, 20000))
        self.assertEqual((rank['growth_alarms'], rank['slow_alarms'], run['alarm_cases']), (1, 0, 1))
        self.assertEqual(rank['worst']['id'], 20)
        self.assertEqual(rank['worst_alarm']['id'], 10)
        self.assertEqual(run['kind']['nested']['alarm_cases'], 1)
        self.assertEqual(run['kind']['phrase']['alarm_cases'], 0)
        self.assertEqual(run['language']['rust']['cases'], 20)

    def test_replay_uses_capture_or_regenerates_with_the_same_settings(self):
        words = shlex.split(report_fuzz.replay(case('a', capture='out dir/a.json', slow_us=0)))
        self.assertEqual(words[words.index('--replay') + 1], 'out dir/a.json')
        self.assertEqual(words[words.index('--slow-us') + 1], '0')
        self.assertNotIn('--seed', words)
        old = case('b', mode='Ranked', timings=[timing('build')])
        del old['deep']
        command = report_fuzz.replay(old)
        self.assertIn('--suite ir --seed 7 --start 3 --cases 1 --small 1024 --large 4096 --top-n 10 --fields',
                      command)
        self.assertTrue(command.endswith(' --deep'))

    def test_literal_scores_keep_misses_and_report_unscored_cases(self):
        old = case('old')
        del old['literal_ranks']
        quality = only_run([case('hit'), case('miss', ranked=0, literal_ranks=[]),
                            case('none', targets=0, literal_ranks=[]), old])['quality']
        self.assertEqual((quality['cases'], quality['scored'], quality['unlabeled'], quality['unmeasured']),
                         (4, 2, 1, 1))
        self.assertEqual([quality[key] for key in report_fuzz.IR], [.5, .25, .125, .25, 1 / 6])

    def test_unavailable_searches_are_neither_hits_nor_misses(self):
        rows = [case('a', 'agent', actions=[action((.5, .5, 0)), action((1, 1, .5))]),
                case('b', 'agent', actions=[action((0, 0, 0), first=None),
                                            action((0, 0, 0), issued=False, first=None, files=0)])]
        quality = only_run(rows)['quality']
        first, last = quality['steps']
        self.assertEqual((first['searches'], first['hits'], first['misses'], first['empty']), (2, 1, 1, 0))
        self.assertEqual((last['searches'], last['unavailable'], last['hits'], last['misses']), (1, 1, 1, 0))
        self.assertEqual(last['per_search']['precision'], .5)
        self.assertEqual(quality['issue'], dict(file=.25, passage=.25, line=0))
        self.assertEqual(quality['final'], dict(file=.5, passage=.5, line=.25))
        for credit in (dict(files=1), dict(first_relevant=1), dict(cumulative_recall=1)):
            row = copy.deepcopy(rows[1])
            row['actions'][1].update(credit)
            with self.subTest(credit), self.assertRaisesRegex(ValueError, 'not issued'):
                report_fuzz.validate(row)

    def test_shorter_episodes_stay_in_the_denominator(self):
        quality = only_run([case('a', 'agent', actions=[action((0, 0, 0)), action((1, 1, 1))]),
                            case('b', 'agent', actions=[action((0, 0, 0))])])['quality']
        self.assertEqual(quality['steps'][1]['absent'], 1)
        self.assertEqual(quality['final']['file'], .5)

    def test_scripted_upper_bound_is_a_separate_run(self):
        old = action((1, 1, 0))
        del old['issued'], old['cumulative_focus_recall']
        rows = [case('new', 'agent', actions=[action((0, 0, 0), first=None)]), case('old', 'agent', actions=[old])]
        runs = report_fuzz.summarize(index(*rows))['runs']
        self.assertEqual([(run['settings']['gated'], run['quality']['final']) for run in runs],
                         [(True, dict(file=0, passage=0, line=0)), (False, dict(file=1, passage=1, line=None))])
        output, error = self.run_main(self.write('runs', *rows))
        self.assertIsNone(error)
        self.assertIn('Availability-gated cumulative recall', output)
        self.assertIn('Scripted upper bound cumulative recall', output)

    def test_check_only_has_unknown_alarms(self):
        row = case('a', timings=[])
        run = only_run([row])
        self.assertIsNone(run['alarm_cases'])
        self.assertEqual(run['stages'], {})
        self.assertEqual(run['quality']['hit'], 1)
        output, _ = self.run_main(self.write('check', row))
        self.assertIn('not measured (--check-only)', output)
        self.assertNotIn('alarm cases', output)

    def test_baseline_compares_only_identical_inputs_and_settings(self):
        rows = [case('same', timings=[timing(ns=3000)], literal_ranks=[1]), case('new'), case('samples')]
        baseline = [case('same'), case('samples', samples=5), case('gone')]
        report = report_fuzz.summarize(index(*rows), index(*baseline))
        change = report['runs'][0]['comparison']
        self.assertEqual(report['baseline_only'], 1)
        self.assertEqual([change[key] for key in ('matched', 'current_only', 'timed', 'different_settings', 'scored')],
                         [2, 1, 1, 1, 2])
        self.assertEqual(change['stages']['rank']['median_ratio'], 3)
        self.assertEqual((change['quality']['mrr']['wins'], change['quality']['mrr']['losses']), (1, 0))
        untimed = only_run([case('same', timings=[])], baseline)['comparison']
        self.assertEqual((untimed['check_only'], untimed['stages'], untimed['scored']), (1, {}, 1))
        with self.assertRaisesRegex(ValueError, 'different targets'):
            only_run([case('same', targets=3)], baseline)
        with self.assertRaisesRegex(ValueError, 'different stages'):
            only_run([case('same', timings=[timing('plan')])], baseline)

    def test_malformed_and_duplicate_rows_are_rejected_with_their_line(self):
        path = self.write('runs', case('a'), case('a'))
        with self.assertRaisesRegex(ValueError, 'runs:2: duplicate input a'):
            report_fuzz.load(path)
        path.write_text(json.dumps(case('a')) + '\n{"suite":')
        with self.assertRaisesRegex(ValueError, 'runs:2: '):
            report_fuzz.load(path)
        for changes in (dict(suite='agent'), dict(literal_ranks=[2, 1]), dict(literal_ranks=[5]),
                        dict(timings=[], slow=['rank'])):
            with self.subTest(changes), self.assertRaises(ValueError):
                report_fuzz.validate(case('a', **changes))

    def test_log_exposes_failures_and_lost_rows(self):
        path, log = self.write('runs', case('a')), self.root / 'log'
        output, error = self.run_main(path)
        self.assertIn('Completion: unverified', output)
        self.assertIn('confirm that the digest matches', output)
        self.assertIsNone(error)
        log.write_text('1 pairs checked, 0 timing candidates in 0.1 s\n')
        output, error = self.run_main(path, '--log', log, '--json')
        self.assertEqual(json.loads(output)['completion'], 'verified')
        self.assertIsNone(error)
        log.write_text('2 pairs checked, 0 timing candidates in 0.1 s\n')
        self.assertIn('logs report 2 cases', self.run_main(path, '--log', log)[1])
        log.write_text('Error: seed 7 case 4 failed, replay with --replay out/x.json\n')
        for result in (path, self.write('empty')):
            output, error = self.run_main(result, '--log', log)
            self.assertIn('Completion: FAILED', output)
            self.assertIn('case 4 failed, replay with --replay out/x.json', error)


if __name__ == '__main__':
    unittest.main()
