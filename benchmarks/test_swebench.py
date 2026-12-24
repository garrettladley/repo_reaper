import argparse
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from issues import searches
from report import summarize
from swebench import PER_REPO, cohort, evaluate, evaluation_tree, isolated_environment, run, session, task_dir


class ExtendedRetrievalTest(unittest.TestCase):
    def test_complement_preserves_the_original_sample(self):
        for n in [1, PER_REPO - 1, PER_REPO, PER_REPO + 1, 100]:
            tasks = [('org/project', f'id{i}') for i in range(n)]
            primary = cohort(tasks, 'balanced')
            additional = cohort(reversed(tasks), 'remaining')
            self.assertEqual(len(primary), min(PER_REPO, n))
            self.assertFalse(set(primary) & set(additional))
            self.assertEqual(primary + additional, cohort(tasks, 'all'))
            self.assertCountEqual(primary + additional, tasks)
        with self.assertRaises(ValueError):
            cohort([('a', 'id'), ('a', 'id')], 'balanced')

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.tasks = [dict(id=f'issue-{i}', base=str(i) * 40, issue=f'Need fix {i}') for i in range(2)]
        self.args = argparse.Namespace(cache=root, output=root / 'new.jsonl', binary=root / 'new',
                                       reference=[root / 'old', root / 'old.jsonl'], split='dev',
                                       action='run', timeout=10, algo='code', lines=None, context_lines=210,
                                       probes='fixed', transport='lines', transient=True, resume=False,
                                       formats=False)
        self.args.binary.write_bytes(b'new')
        self.args.reference[0].write_bytes(b'old')

    def test_existing_corpus_survives_exception(self):
        task = self.tasks[0]
        dest = task_dir(self.root, task)
        dest.mkdir(parents=True)
        data = dest / f"{task['id']}.json"
        data.write_text('{}')
        with self.assertRaises(RuntimeError):
            with evaluation_tree(self.root, task, True) as path:
                self.assertEqual(path, dest)
                raise RuntimeError('stop')
        self.assertTrue(data.exists())

    def test_corpus_boundary_is_empty_and_outside_the_search_tree(self):
        (self.root / 'tree').mkdir()
        env = isolated_environment(self.root)
        self.assertEqual(env['HOME'], env['XDG_CONFIG_HOME'])
        marker = self.root / '.git'
        self.assertEqual(Path(env['HOME']), marker)
        self.assertFalse(list((self.root / 'tree').iterdir()))
        self.assertEqual(isolated_environment(self.root), env)
        (marker / 'config').write_text('preserve')
        with self.assertRaises(ValueError):
            isolated_environment(self.root)
        self.assertEqual((marker / 'config').read_text(), 'preserve')

    def test_reject_incomplete_walk_even_if_ranking_looks_plausible(self):
        task = dict(id='test', repo='org/name', base='rev', dataset='verified')
        data = dict(queries={'title': 'term'}, literals=['term'], files=2, rg=[])
        (self.root / 'test.json').write_text(json.dumps(data))
        coverage = dict(indexed_documents=2, skipped_documents=0, respect_gitignore=False)
        report = dict(file_retrieval=dict(queries=[dict(query='term', retrieved_docs=['a'])]))

        def check(extra):
            with patch('swebench.subprocess.check_output', return_value=json.dumps({**report, **extra})) as cmd:
                row = evaluate(self.root, task, Path('rr'), None, 5, dest=self.root)
                argv = cmd.call_args.args[0]
                self.assertEqual(argv[argv.index('--respect-gitignore') + 1], 'false')
                self.assertEqual(Path(cmd.call_args.kwargs['env']['HOME']), self.root / '.git')
                return row

        self.assertTrue(check(dict(corpus=coverage))['checked_count'])
        self.assertNotIn('checked_count', check({}))
        for bad in [dict(indexed_documents=1), dict(skipped_documents=1), dict(respect_gitignore=True)]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'coverage'):
                check(dict(corpus={**coverage, **bad}))

    def test_paired_runs_reuse_one_tree_and_resume_partial_pairs(self):
        seen = []

        def prepare(cache, task, dest):
            dest.mkdir()
            (dest / 'id').write_text(task['id'])

        def evaluate(cache, task, binary, algo, timeout, lines, pipeline, strategy, transport, total, dest,
                     selection, formats):
            self.assertIsNone(selection)
            self.assertFalse(formats)
            self.assertEqual((dest / 'id').read_text(), task['id'])
            self.assertEqual((algo, lines, total), ('code', None, 210) if binary.name == 'new'
                             else (None, None, None))
            seen.append((binary.name, dest))
            fingerprint = session(cache, task, strategy, binary, timeout)[1]
            return dict(id=task['id'], base=task['base'], query_hash=fingerprint, lines=lines,
                        context_lines=total, seconds=0.01)

        with patch('swebench.prepare', side_effect=prepare), patch('swebench.evaluate', side_effect=evaluate), \
                redirect_stderr(io.StringIO()):
            run(self.args, self.tasks)
            self.assertEqual([b for b, _ in seen], ['new', 'old', 'old', 'new'])
            self.assertEqual(seen[0][1], seen[1][1])
            self.assertEqual(seen[2][1], seen[3][1])
            self.assertTrue(all(not path.exists() for _, path in seen))
            ref = self.args.reference[1]
            ref.write_text(ref.read_text().splitlines()[0] + '\n')
            self.args.resume = True
            seen.clear()
            run(self.args, self.tasks)
            self.assertEqual([b for b, _ in seen], ['old'])
            self.assertEqual([json.loads(t)['id'] for t in ref.read_text().splitlines()],
                             [t['id'] for t in self.tasks])
            saved = ref.read_text()
            legacy = list(map(json.loads, saved.splitlines()))
            for record in legacy:
                del record['corpus_policy']
            ref.write_text(''.join(json.dumps(row) + '\n' for row in legacy))
            with self.assertRaisesRegex(ValueError, 'corpus policy'):
                run(self.args, self.tasks)
            ref.write_text(saved)
            self.args.binary.write_bytes(b'different')
            with self.assertRaises(ValueError):
                run(self.args, self.tasks)

    def test_formats_share_labels_and_do_not_resume_a_plain_run(self):
        self.args.formats = True
        self.args.context_lines = None
        self.args.transient = False
        issue = 'Broken `buildFile`\r\n\n  Deuxième ligne.'
        task = dict(self.tasks[0], issue=issue, repo='owner/name', dataset='multi')
        dest = task_dir(self.root, task)
        (dest / 'tree').mkdir(parents=True)
        original, literals = searches(issue)
        data = dict(queries=original, literals=literals, relevant={'hidden.py': []}, rg=[])
        prepared = dest / (task['id'] + '.json')
        prepared.write_text(json.dumps(data))
        queries, same = searches(issue, formats=True)
        self.assertEqual(same, literals)
        self.assertEqual({k: queries[k] for k in original}, original)
        self.assertEqual(queries['collapsed'], 'Broken `buildFile` Deuxième ligne.')
        for style in ('markdown', 'request', 'subject', 'tagged'):
            self.assertIn(issue, queries[style])

        def search(argv, **kwargs):
            payload = Path(argv[argv.index('--eval-data') + 1]).read_text()
            self.assertNotIn('hidden.py', payload)
            examples = json.loads(payload)['examples']
            self.assertEqual([row['query'] for row in examples], list(queries.values()))
            self.assertTrue(all(row['results'] == [] for row in examples))
            result = [dict(query=q, retrieved_docs=[]) for q in queries.values()]
            return json.dumps(dict(file_retrieval=dict(queries=result)))

        with patch('swebench.subprocess.check_output', side_effect=search) as cmd, redirect_stderr(io.StringIO()):
            run(self.args, [task])
            self.assertEqual(cmd.call_count, 2)
            self.args.resume = True
            run(self.args, [task])
            self.assertEqual(cmd.call_count, 2)
            self.args.formats = False
            with self.assertRaisesRegex(ValueError, 'different benchmark'):
                run(self.args, [task])
        self.assertEqual(json.loads(prepared.read_text()), data)
        row = json.loads(self.args.output.read_text())
        self.assertEqual(row['relevant'], data['relevant'])
        self.assertEqual(set(row['ranked']), {*queries, 'rg'})

    def test_direct_queries_hide_issue_and_fix_and_share_one_selector(self):
        self.args.probes = 'suggested'
        self.args.context_lines = None
        self.args.transient = False
        tasks = [dict(task, repo='owner/name', dataset='verified') for task in self.tasks]
        for task in tasks:
            dest = task_dir(self.root, task)
            (dest / 'tree').mkdir(parents=True)
            data = dict(queries={'issue': task['issue']}, literals=['original'], relevant={'gold.py': []},
                        files=1, bytes=18, missing=[])
            (dest / (task['id'] + '.json')).write_text(json.dumps(data))
        calls = []

        def search(argv, **kwargs):
            data = json.loads(Path(argv[argv.index('--eval-data') + 1]).read_text())
            examples = data['examples']
            queries = [e['query'] for e in examples]
            self.assertTrue(all(e['results'] == [] and not e['narrative'] for e in examples))
            self.assertNotIn('gold.py', json.dumps(data))
            calls.append(queries)
            result = [dict(query=q, retrieved_docs=['gold.py'] if q else []) for q in queries]
            return json.dumps(dict(file_retrieval=dict(queries=result)))

        with patch('swebench.ripgrep', return_value=['gold.py']) as grep, \
                patch('swebench.agent.suggest', side_effect=[['class User', 'register'], []]) as select, \
                patch('swebench.subprocess.check_output', side_effect=search), redirect_stderr(io.StringIO()):
            run(self.args, tasks)
        self.assertEqual(select.call_count, 2)
        self.assertTrue(all(call.args[0] == self.args.binary for call in select.call_args_list))
        grep.assert_called_once()
        self.assertEqual(calls, [['class User', 'class User register']] * 2 + [['', '']] * 2)
        rows = {row['id']: row for row in map(json.loads, self.args.output.read_text().splitlines())}
        stats = summarize(rows)
        self.assertEqual(stats['tasks_with_probes'], 1)
        self.assertEqual(stats['first_probe']['recall'], 0.5)
        self.assertEqual(stats['given_probes']['literals']['recall'], 1.0)
        rows['issue-1']['ranked']['literals'].append('gold.py')
        with self.assertRaisesRegex(ValueError, 'inconsistent direct'):
            summarize(rows)

    def test_invalid_outputs_fail_before_writing(self):
        args = self.args
        args.reference[1].write_text('preserve')
        with self.assertRaises(FileExistsError):
            run(args, self.tasks)
        self.assertFalse(args.output.exists())
        args.reference[1] = args.output
        with self.assertRaises(ValueError):
            run(args, self.tasks)
        self.assertFalse(args.output.exists())


if __name__ == '__main__':
    unittest.main()
