from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from report import validate
from swebench import evaluate, prepare, task_dir
from task_sources import FILES, LIVE_PROJECTS, panel, parquet, questions, references, task


PATCH = 'diff --git a/x.cs b/x.cs\n--- a/x.cs\n+++ b/x.cs\n@@ -1 +1 @@\n-old\n+new\n'
INSERT = 'diff --git a/y b/y\n--- /dev/null\n+++ b/y\n@@ -0,0 +1 @@\n+new\n'


def issue(name, repo='org/repo', source='pro', change=PATCH):
    return task(source, repo, name, '1' * 40, 'repair the queue', 'C#', patch=change)


class SourceTest(unittest.TestCase):
    def test_hashes_cover_every_source_and_reject_corruption(self):
        lines = Path(__file__).with_name('task_sources.sha256').read_text().splitlines()
        self.assertEqual(sorted(x.split()[1] for x in lines), sorted(k + '.parquet' for k in FILES))
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            (cache / 'atlas.parquet').write_bytes(b'unexpected')
            with self.assertRaises(ValueError):
                parquet(cache, 'atlas', False)

    def test_only_localizable_tasks_and_exclusive_projects(self):
        sources = [('pro', [issue('a', 'org/Repo'), issue('b', 'org/original'),
                            issue('c', 'org/new', change=INSERT)]),
                   ('live-cs', [issue('d', 'org/repo', 'live-cs'), issue('e', 'org/other', 'live-cs')])]
        rows = list(panel(sources, {'org/original'}, 'balanced'))
        self.assertEqual([r['id'] for r in rows], ['pro-a', 'live-cs-e'])
        self.assertEqual([r['repo'] for r in rows], ['org/repo', 'org/other'])

    def test_input_order_and_task_count_do_not_change_project_weights(self):
        rows = [issue(str(i), f'org/r{i % 10}', 'live-cs') for i in range(40)]

        def select(items, sample):
            return [r['id'] for r in panel([('live-cs', items)], set(), sample)]
        first = select(rows, 'balanced')
        rest = select(rows, 'remaining')
        self.assertEqual(first, select(reversed(rows), 'balanced'))
        self.assertEqual(len(first), 2 * LIVE_PROJECTS)
        self.assertFalse(set(first).intersection(rest))
        self.assertCountEqual(first + rest, select(rows, 'all'))
        with self.assertRaises(ValueError):
            list(panel([('pro', [issue('a'), issue('a')])], set(), 'all'))

    def test_reject_unsafe_names_and_revision_expressions(self):
        for repo, ident, base in [('org/..', 'id', '1' * 40), ('/repo', 'id', '1' * 40),
                                  ('owner/repo', '../id', '1' * 40), ('o/r', 'id', 'HEAD')]:
            with self.assertRaises(ValueError):
                task('pro', repo, ident, base, 'question', 'go')

    def test_unprompted_exact_paths_only(self):
        files = {'pkg/queue.go', 'src/body.rs', 'lib/state.py', 'README.md', 'src/lib/state.py'}
        answer = ('Trace ./pkg/queue.go:4, src/body.rs, src/body.rs and src/lib/state.py. '
                  'See README.md or missing/topic.go. Do not credit archive/lib/state.py.')
        self.assertEqual(references('How does Queue.go call the handler?', answer, files),
                         {'src/body.rs': [], 'src/lib/state.py': []})
        self.assertFalse(references('', 'archives/src/body.rs src/body.rs.bak', files))

    def test_unscorable_questions_are_counted_and_answers_do_not_reach_search(self):
        rows = [task('atlas', 'a/b', str(i), 'a' * 40, 'How is the queue drained?', 'Go', answer=answer)
                for i, answer in enumerate(('See lib/worker.go in the scheduler.', 'No file named.'))]
        with patch('task_sources.subprocess.check_output', return_value=b'lib/worker.go\0') as git:
            with redirect_stderr(StringIO()) as log:
                selected = questions(rows, lambda repo: '/unused')
        self.assertEqual(git.call_count, 1)
        self.assertIn('1/2', log.getvalue())
        row, = selected
        self.assertNotIn('answer', row)

        def search(args, **kwargs):
            raw = Path(args[args.index('--eval-data') + 1]).read_text()
            self.assertNotIn('worker.go', raw)
            self.assertNotIn('scheduler', raw)
            queries = [dict(query=e['query'], retrieved_docs=[]) for e in json.loads(raw)['examples']]
            return json.dumps(dict(file_retrieval=dict(queries=queries))).encode()

        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            dest = task_dir(cache, row)
            (dest / 'tree/lib').mkdir(parents=True)
            (dest / 'tree/lib/worker.go').write_text('queue\n')
            (dest / 'size.json').write_text('{"files": 1, "bytes": 6}')
            with patch('builtins.print'):
                prepare(cache, row)
            with patch('swebench.subprocess.check_output', side_effect=search):
                result = evaluate(cache, row, 'rr', None, 30)
            self.assertEqual(result['relevant'], {'lib/worker.go': []})
            self.assertEqual(result['language'], 'go')
            with self.assertRaises(ValueError):
                validate({'a': result, 'b': dict(result, dataset='pro')})
