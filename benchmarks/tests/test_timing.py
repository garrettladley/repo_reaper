import json
import os
import sys
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

from benchmarks.common.process import Command, Measurement, interleave, run
from benchmarks.generated import mix
from benchmarks.generated.fixture import Example, patterns
from benchmarks.issues.corpus import CORPUS_POLICY, task_dir
from benchmarks.issues.runs import SizedTree, representatives
from benchmarks.issues.sampling import split
from benchmarks.tests.support import changed, issue_row
from benchmarks.timing import cache, command, latency, repos


def constant(n: float) -> Measurement:
    return Measurement(samples=[], median={'ms': n, 'cpu_ms': n, 'rss_mib': n})


class RepositoryTest(unittest.TestCase):
    def test_mixed_source_manifest_contains_only_checked_development_roots(self) -> None:
        repo = next(f'org/{i}' for i in range(50) if split(f'org/{i}') == 'dev')
        row = changed(
            issue_row({'issue': ['src/lib.rs']}, repo),
            split='dev',
            mode='run',
            corpus_policy=CORPUS_POLICY,
            checked_count=True,
            base='1' * 40,
            files=5,
            bytes=16,
            relevant={'hidden.rs': []},
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'run.jsonl'
            (task_dir(path.parent, row) / 'tree').mkdir(parents=True)
            path.write_text(json.dumps(row))
            (result,) = mix.sources([path])
            self.assertEqual(set(result), {'root', 'base', 'name', 'files', 'bytes'})
            changes: list[dict[str, object]] = [{'split': 'test'}, {'checked_count': False}, {'mode': 'agent'}]
            for change in changes:
                path.write_text(json.dumps({**row, **change}))
                with self.assertRaises(ValueError):
                    list(mix.sources([path]))
            other = next(f'org/{i}' for i in range(50) if split(f'org/{i}') == 'test')
            path.write_text(json.dumps({**row, 'split': 'test', 'repo': other}))
            with self.assertRaises(ValueError):
                list(mix.sources([path]))
            self.assertEqual(next(mix.sources([path], 'test'))['name'], other)
            path.write_text(json.dumps({**row, 'split': 'test'}))
            with self.assertRaises(ValueError):
                list(mix.sources([path], 'test'))

    def test_representatives_ignore_ranks_and_use_deterministic_ties(self) -> None:
        rows = [
            SizedTree(repo=repo, id=ident, bytes=size)
            for repo, ident, size in [('b', 'm', 5), ('a', 'c', 100), ('a', 'y', 10), ('a', 'a', 10), ('b', 'z', 4)]
        ]
        for order in (rows, rows[::-1]):
            self.assertEqual([r['id'] for r in representatives(order)], ['y', 'm'])

    def test_ratios_give_each_repository_one_vote(self) -> None:
        def sample(repo: str, baseline: float, candidate: float) -> repos.Comparison:
            return repos.Comparison(
                repo=repo,
                baseline=repos.SearchResult(output_sha256='', **constant(baseline)),
                candidate=repos.SearchResult(output_sha256='', **constant(candidate)),
            )

        samples = [sample('a', 900, 300), sample('b', 1, 3)]
        timing = repos.ratios(samples)['ms']
        self.assertAlmostEqual(timing['candidate_over_baseline'], 1)
        self.assertEqual((timing['worst_repo'], timing['faster_or_smaller']), ('b', 1))
        with self.assertRaises(ValueError):
            repos.ratios(samples + samples)

    def test_measurement_uses_child_environment_without_mutating_parent(self) -> None:
        # Some interpreters write bytecode caches under HOME.
        with tempfile.TemporaryDirectory() as home:
            check = 'import os,sys; sys.exit(os.environ["HOME"] != sys.argv[1])'
            before = os.environ.get('HOME')
            interleave([[sys.executable, '-c', check, home]], 1, env={**os.environ, 'HOME': home})
            self.assertEqual(os.environ.get('HOME'), before)


class CacheTest(unittest.TestCase):
    def test_warm_snapshot_is_unchanged_and_outputs_are_identical(self) -> None:
        def response(argv: Command) -> bytes:
            if '--reindex' in argv:
                snapshot = Path(argv[argv.index('--index-dir') + 1]) / 'ranked.rr'
                snapshot.parent.mkdir(exist_ok=True)
                snapshot.write_bytes(b'content')
            return b'[]'

        def untimed(commands: Sequence[Command], _runs: int) -> list[Measurement]:
            return [constant(0) for _ in commands]

        with (
            tempfile.TemporaryDirectory() as temp,
            patch('benchmarks.timing.cache.subprocess.check_output', side_effect=response),
            patch('benchmarks.timing.cache.interleave', side_effect=untimed) as interleaved,
        ):

            def measure(frozen: bool = False) -> list[cache.CacheRow]:
                return list(cache.measure(['a', 'b'], Path('root'), '-x', 3, Path(temp), frozen))

            self.assertEqual(
                [(r['binary'], r['mode'], r['disk_bytes']) for r in measure()],
                [('a', 'rebuild', 7), ('b', 'rebuild', 7), ('a', 'warm', 7), ('b', 'warm', 7)],
            )
            warm = interleaved.call_args.args[0]
            self.assertNotEqual(warm[0][2], warm[1][2])
            self.assertEqual(warm[0][-2:], ['--', '-x'])

            self.assertEqual(
                [row['mode'] for row in measure(frozen=True)], ['rebuild'] * 2 + ['warm'] * 2 + ['frozen'] * 2
            )
            reads = interleaved.call_args.args[0]
            self.assertEqual(reads[2], ['a', '--frozen-index', *reads[0][1:]])
            self.assertEqual(reads[3], ['b', '--frozen-index', *reads[1][1:]])

            def corrupt(commands: Sequence[Command], runs: int) -> list[Measurement]:
                if '--reindex' not in commands[0]:
                    (Path(temp) / '1' / 'ranked.rr').write_bytes(b'changed size')
                return untimed(commands, runs)

            interleaved.side_effect = corrupt
            with self.assertRaisesRegex(ValueError, 'rewrote'):
                measure()
        with (
            patch('benchmarks.timing.cache.subprocess.check_output', side_effect=[b'[]', b'[1]']),
            self.assertRaisesRegex(ValueError, 'ranked output'),
        ):
            list(cache.measure(['a'], Path('root'), 'x', 1, Path('unused')))


class LatencyTest(unittest.TestCase):
    def test_pipes_flush_in_order_and_reject_wrong_responses(self) -> None:
        script = 'import sys\nfor line in sys.stdin: print(line.strip(), flush=True)'
        responses = [latency.reference([sys.executable, '-c', f'print("[{n}]")']) for n in [1, 2]]
        payload = [b'[1]\n', b'[2]\n']
        echo = [sys.executable, '-c', script]
        self.assertEqual(len(latency.session(echo, payload, responses)), 2)
        with self.assertRaisesRegex(ValueError, 'response 1'):
            latency.session(echo, payload[::-1], responses)

    def test_generated_regex_workload_needs_no_fix_or_labels(self) -> None:
        items = [Example(query_shape='identifier', query=f'where is read_log_event_{n} defined') for n in range(4)]
        for n, pattern in enumerate(patterns(items)):
            self.assertRegex(f'read_log_event_{n}', pattern)


@unittest.skipUnless(hasattr(os, 'wait4'), 'needs per-child resource usage')
class MeasurementTest(unittest.TestCase):
    def test_first_byte_timing_drains_the_pipe_and_rejects_empty_output(self) -> None:
        row = run([sys.executable, '-c', 'print("x" * (1 << 20))'], first_byte=True)
        self.assertTrue(0 < row['first_ms'] <= row['ms'])
        with self.assertRaisesRegex(ValueError, 'no stdout'):
            run([sys.executable, '-c', 'pass'], first_byte=True)

    def test_each_process_reads_the_entire_stream(self) -> None:
        check = [sys.executable, '-c', 'import sys; sys.exit(sys.stdin.read() != "sample")']
        with tempfile.TemporaryFile() as stream:
            stream.write(b'sample')
            stream.flush()
            results = interleave([check, check], 2, stream.fileno())
        self.assertEqual([len(r['samples']) for r in results], [2, 2])
        self.assertEqual(set(results[0]['median']), {'cpu_ms', 'ms', 'rss_mib'})

    def test_cli_rewinds_before_each_warmup_and_sample(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'stream'
            source.write_bytes(b'payload')
            argv = [
                'command',
                '--runs',
                '1',
                '--input',
                str(source),
                '--baseline',
                sys.executable,
                sys.executable,
                '-c',
                'import sys; sys.exit(sys.stdin.buffer.read() != b"payload")',
            ]
            with patch.object(sys, 'argv', argv), patch('builtins.print') as output:
                command.main()
            self.assertEqual(output.call_count, 2)

    def test_alternates_order_and_preserves_binary_labels(self) -> None:
        with patch('benchmarks.common.process.run', side_effect=[{'ms': m} for m in (1, 7, 9, 3)]) as timed:
            results = interleave([['a'], ['b']], 2)
            self.assertEqual([call.args[0] for call in timed.call_args_list], [['a'], ['b'], ['b'], ['a']])
            self.assertEqual([r['median']['ms'] for r in results], [2, 8])
        with self.assertRaises(ValueError):
            interleave([['a']], 0)
