import json
import tempfile
import unittest
from collections.abc import Iterable
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from benchmarks.issues.corpus import prepare, task_dir
from benchmarks.issues.datasets import FILES, extra_task, parquet
from benchmarks.issues.evaluate import evaluate_direct
from benchmarks.issues.models import RunConfig, SampleMode, Task
from benchmarks.issues.runs import validate
from benchmarks.issues.sampling import LIVE_PROJECTS, panel, questions, references
from benchmarks.tests.support import changed

PATCH = 'diff --git a/x.cs b/x.cs\n--- a/x.cs\n+++ b/x.cs\n@@ -1 +1 @@\n-old\n+new\n'
INSERT = 'diff --git a/y b/y\n--- /dev/null\n+++ b/y\n@@ -0,0 +1 @@\n+new\n'


def issue(name: str, repo: str = 'org/repo', source: str = 'pro', change: str = PATCH) -> Task:
    result = extra_task(source, repo, name, '1' * 40, 'repair the queue', 'C#')
    result['patch'] = change
    return result


def question(name: str, answer: str) -> Task:
    result = extra_task('atlas', 'a/b', name, 'a' * 40, 'How is the queue drained?', 'Go')
    result['answer'] = answer
    return result


class SourceTest(unittest.TestCase):
    def test_hashes_cover_every_source_and_reject_corruption(self) -> None:
        lines = (Path(__file__).parents[1] / 'issues' / 'datasets.sha256').read_text().splitlines()
        self.assertEqual(sorted(x.split()[1] for x in lines), sorted(k + '.parquet' for k in FILES))
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            (cache / 'atlas.parquet').write_bytes(b'unexpected')
            with self.assertRaises(ValueError):
                parquet(cache, 'atlas', False)

    def test_only_localizable_tasks_and_exclusive_projects(self) -> None:
        sources = [
            ('pro', [issue('a', 'org/Repo'), issue('b', 'org/original'), issue('c', 'org/new', change=INSERT)]),
            ('live-cs', [issue('d', 'org/repo', 'live-cs'), issue('e', 'org/other', 'live-cs')]),
        ]
        rows = list(panel(sources, {'org/original'}, 'balanced'))
        self.assertEqual([r['id'] for r in rows], ['pro-a', 'live-cs-e'])
        self.assertEqual([r['repo'] for r in rows], ['org/repo', 'org/other'])

    def test_input_order_and_task_count_do_not_change_project_weights(self) -> None:
        rows = [issue(str(i), f'org/r{i % 10}', 'live-cs') for i in range(40)]

        def select(items: Iterable[Task], sample: SampleMode) -> list[str]:
            return [r['id'] for r in panel([('live-cs', items)], set(), sample)]

        first = select(rows, 'balanced')
        rest = select(rows, 'remaining')
        self.assertEqual(first, select(reversed(rows), 'balanced'))
        self.assertEqual(len(first), 2 * LIVE_PROJECTS)
        self.assertFalse(set(first).intersection(rest))
        self.assertCountEqual(first + rest, select(rows, 'all'))
        with self.assertRaises(ValueError):
            list(panel([('pro', [issue('a'), issue('a')])], set(), 'all'))

    def test_reject_unsafe_names_and_revision_expressions(self) -> None:
        for repo, ident, base in [
            ('org/..', 'id', '1' * 40),
            ('/repo', 'id', '1' * 40),
            ('owner/repo', '../id', '1' * 40),
            ('o/r', 'id', 'HEAD'),
        ]:
            with self.assertRaises(ValueError):
                extra_task('pro', repo, ident, base, 'question', 'go')

    def test_unprompted_exact_paths_only(self) -> None:
        files = {'pkg/queue.go', 'src/body.rs', 'lib/state.py', 'README.md', 'src/lib/state.py'}
        answer = (
            'Trace ./pkg/queue.go:4, src/body.rs, src/body.rs and src/lib/state.py. '
            'See README.md or missing/topic.go. Do not credit archive/lib/state.py.'
        )
        self.assertEqual(
            references('How does Queue.go call the handler?', answer, files),
            {'src/body.rs': [], 'src/lib/state.py': []},
        )
        self.assertFalse(references('', 'archives/src/body.rs src/body.rs.bak', files))

    def test_unscorable_questions_are_counted_and_answers_do_not_reach_search(self) -> None:
        rows = [
            question(str(i), answer)
            for i, answer in enumerate(('See lib/worker.go in the scheduler.', 'No file named.'))
        ]
        with (
            patch('benchmarks.issues.sampling.subprocess.check_output', return_value=b'lib/worker.go\0') as git,
            redirect_stderr(StringIO()) as log,
        ):
            selected = questions(rows, lambda _: Path('/unused'))
        self.assertEqual(git.call_count, 1)
        self.assertIn('1/2', log.getvalue())
        (row,) = selected
        self.assertNotIn('answer', row)

        def search(args: list[str], **_kwargs: object) -> bytes:
            raw = Path(args[args.index('--eval-data') + 1]).read_text()
            self.assertNotIn('worker.go', raw)
            self.assertNotIn('scheduler', raw)
            queries = [{'query': e['query'], 'retrieved_docs': []} for e in json.loads(raw)['examples']]
            return json.dumps({'file_retrieval': {'queries': queries}}).encode()

        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            dest = task_dir(cache, row)
            (dest / 'tree/lib').mkdir(parents=True)
            (dest / 'tree/lib/worker.go').write_text('queue\n')
            (dest / 'size.json').write_text('{"files": 1, "bytes": 6}')
            with patch('builtins.print'):
                prepare(cache, row)
            with patch('benchmarks.issues.evaluate.subprocess.check_output', side_effect=search):
                result = evaluate_direct(RunConfig(cache, Path('rr'), cache / 'out', 'dev'), row, dest)
            self.assertEqual(result['relevant'], {'lib/worker.go': []})
            self.assertEqual(result['language'], 'go')
            with self.assertRaises(ValueError):
                validate({'a': result, 'b': changed(result, dataset='pro')})
