import io
import json
import tempfile
import unittest
from collections.abc import Callable
from contextlib import redirect_stderr
from dataclasses import replace
from pathlib import Path
from typing import TypedDict, override
from unittest.mock import patch

from benchmarks.common.data import parse_json, read_jsonl
from benchmarks.issues.corpus import evaluation_tree, isolated_environment, task_dir
from benchmarks.issues.evaluate import Evaluation, evaluate_direct, select
from benchmarks.issues.models import Labels, Prepared, Row, RunConfig, SampleMode, Task
from benchmarks.issues.queries import searches
from benchmarks.issues.report import summarize
from benchmarks.issues.runner import run
from benchmarks.issues.sampling import PER_REPO, cohort
from benchmarks.tests.support import changed, issue_row

SEARCH = 'benchmarks.issues.evaluate.subprocess.check_output'


def make_task(name: str, issue: str = 'Need fix', base: str = '0' * 40) -> Task:
    return Task(id=name, repo='owner/name', base=base, dataset='verified', issue=issue)


def prepared(task: Task, relevant: Labels, files: int = 1) -> Prepared:
    queries, literals = searches(task['issue'])
    return Prepared(
        queries=queries,
        literals=literals,
        relevant=relevant,
        rg=[],
        files=files,
        bytes=18,
        missing=[],
        candidates=0,
        candidate_hits=0,
    )


class Example(TypedDict):
    query: str
    narrative: str
    results: list[object]


class SearchInput(TypedDict):
    examples: list[Example]


def respond(retrieved: Callable[[str], list[str]], seen: list[list[str]]) -> Callable[[list[str]], bytes]:
    """Stand in for the CLI. Check that no label reaches it and record its queries."""

    def search(argv: list[str], **_kwargs: object) -> bytes:
        payload = Path(argv[argv.index('--eval-data') + 1]).read_text()
        examples = parse_json(SearchInput, payload)['examples']
        if 'gold.py' in payload or any(row['results'] != [] or row['narrative'] for row in examples):
            raise AssertionError('labels reached the search')
        queries = [row['query'] for row in examples]
        seen.append(queries)
        results = [{'query': query, 'retrieved_docs': retrieved(query)} for query in queries]
        return json.dumps({'file_retrieval': {'queries': results}}).encode()

    return search


class ExtendedRetrievalTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.tasks = [make_task(f'issue-{i}', f'Need fix {i}', str(i) * 40) for i in range(2)]
        self.old_binary, self.old_output = root / 'old', root / 'old.jsonl'
        self.config = RunConfig(
            cache=root,
            output=root / 'new.jsonl',
            binary=root / 'new',
            reference=(self.old_binary, self.old_output),
            split='dev',
            timeout=10,
            algo='code',
            context_lines=210,
            transient=True,
        )
        self.config.binary.write_bytes(b'new')
        self.old_binary.write_bytes(b'old')

    def save(self, task: Task, data: Prepared) -> Path:
        dest = task_dir(self.root, task)
        (dest / 'tree').mkdir(parents=True)
        path = dest / f'{task["id"]}.json'
        path.write_text(json.dumps(data))
        return path

    def test_complement_preserves_the_original_sample(self) -> None:
        for n in [1, PER_REPO - 1, PER_REPO, PER_REPO + 1, 100]:
            tasks = [make_task(f'id{i}') for i in range(n)]
            primary = cohort(tasks, 'balanced')
            additional = cohort(reversed(tasks), 'remaining')
            self.assertEqual(len(primary), min(PER_REPO, n))
            self.assertFalse({task['id'] for task in primary} & {task['id'] for task in additional})
            self.assertEqual(primary + additional, cohort(tasks, 'all'))
            self.assertCountEqual(primary + additional, tasks)
        samples: list[SampleMode] = ['balanced', 'remaining', 'all']
        for sample in samples:
            with self.assertRaises(ValueError):
                cohort([make_task('id'), make_task('id')], sample)

    def test_existing_corpus_survives_exception(self) -> None:
        task = self.tasks[0]
        data = self.save(task, prepared(task, {}))
        with self.assertRaises(RuntimeError), evaluation_tree(self.root, task, True) as path:
            self.assertEqual(path, data.parent)
            raise RuntimeError('stop')
        self.assertTrue(data.exists())

    def test_corpus_boundary_is_empty_and_outside_the_search_tree(self) -> None:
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

    def test_reject_incomplete_walk_even_if_ranking_looks_plausible(self) -> None:
        task = make_task('test', 'term')
        dest = self.save(task, prepared(task, {}, files=2)).parent
        config = RunConfig(self.root, Path('rr'), self.root / 'out', 'dev', timeout=5)
        report = Evaluation(
            file_retrieval={
                'queries': [{'query': query, 'retrieved_docs': ['a']} for query in searches('term')[0].values()]
            }
        )

        def check(extra: dict[str, object]) -> Row:
            with patch(SEARCH, return_value=json.dumps({**report, **extra}).encode()) as cmd:
                row = evaluate_direct(config, task, dest)
                argv = cmd.call_args.args[0]
                self.assertEqual(argv[argv.index('--respect-gitignore') + 1], 'false')
                self.assertEqual(Path(cmd.call_args.kwargs['env']['HOME']), dest / '.git')
                return row

        coverage: dict[str, object] = {'indexed_documents': 2, 'skipped_documents': 0, 'respect_gitignore': False}
        self.assertTrue(check({'corpus': coverage})['checked_count'])
        self.assertNotIn('checked_count', check({}))
        invalid: list[dict[str, object]] = [
            {'indexed_documents': 1},
            {'skipped_documents': 1},
            {'respect_gitignore': True},
        ]
        for bad in invalid:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'coverage'):
                check({'corpus': {**coverage, **bad}})

    def test_paired_runs_reuse_one_tree_and_resume_partial_pairs(self) -> None:
        seen: list[tuple[str, Path]] = []

        def prepare(_cache: Path, task: Task, dest: Path) -> None:
            dest.mkdir()
            (dest / 'id').write_text(task['id'])

        def evaluate(job: RunConfig, task: Task, dest: Path, probes: object) -> Row:
            self.assertIsNone(probes)
            self.assertFalse(job.formats)
            self.assertEqual((dest / 'id').read_text(), task['id'])
            self.assertEqual(
                (job.algo, job.lines, job.context_lines),
                ('code', None, 210) if job.binary.name == 'new' else (None, None, None),
            )
            seen.append((job.binary.name, dest))
            return changed(
                issue_row({}),
                id=task['id'],
                base=task['base'],
                split=job.split,
                algo=job.algo,
                query_hash=select(job, task).fingerprint,
                lines=job.lines,
                context_lines=job.context_lines,
                corpus_policy='isolated-text-v1',
            )

        resumed = replace(self.config, resume=True)
        with (
            patch('benchmarks.issues.corpus.prepare', side_effect=prepare),
            patch('benchmarks.issues.runner.evaluate_direct', side_effect=evaluate),
            redirect_stderr(io.StringIO()),
        ):
            run(self.config, self.tasks)
            self.assertEqual([b for b, _ in seen], ['new', 'old', 'old', 'new'])
            self.assertEqual(seen[0][1], seen[1][1])
            self.assertEqual(seen[2][1], seen[3][1])
            self.assertTrue(all(not path.exists() for _, path in seen))
            ref = self.old_output
            ref.write_text(ref.read_text().splitlines()[0] + '\n')
            seen.clear()
            run(resumed, self.tasks)
            self.assertEqual([b for b, _ in seen], ['old'])
            self.assertEqual([row['id'] for row in read_jsonl(Row, ref)], [t['id'] for t in self.tasks])
            saved = ref.read_text()
            legacy = list(read_jsonl(Row, ref))
            for record in legacy:
                del record['corpus_policy']
            ref.write_text(''.join(json.dumps(row) + '\n' for row in legacy))
            with self.assertRaisesRegex(ValueError, 'corpus policy'):
                run(resumed, self.tasks)
            ref.write_text(saved)
            self.config.binary.write_bytes(b'different')
            with self.assertRaises(ValueError):
                run(resumed, self.tasks)

    def test_formats_share_labels_and_do_not_resume_a_plain_run(self) -> None:
        config = replace(self.config, formats=True, context_lines=None, transient=False)
        issue = 'Broken `buildFile`\r\n\n  Deuxième ligne.'
        task = make_task('issue-0', issue)
        data = prepared(task, {'gold.py': []})
        saved = self.save(task, data)
        original = data['queries']
        queries, same = searches(issue, formats=True)
        self.assertEqual(same, data['literals'])
        self.assertEqual({k: queries[k] for k in original}, original)
        self.assertEqual(queries['collapsed'], 'Broken `buildFile` Deuxième ligne.')
        for style in ('markdown', 'request', 'subject', 'tagged'):
            self.assertIn(issue, queries[style])
        seen: list[list[str]] = []
        with patch(SEARCH, side_effect=respond(lambda _: [], seen)), redirect_stderr(io.StringIO()):
            run(config, [task])
            self.assertEqual(seen, [list(queries.values())] * 2)
            run(replace(config, resume=True), [task])
            self.assertEqual(len(seen), 2)
            with self.assertRaisesRegex(ValueError, 'different benchmark'):
                run(replace(config, resume=True, formats=False), [task])
        self.assertEqual(json.loads(saved.read_text()), data)
        (row,) = read_jsonl(Row, config.output)
        self.assertEqual(row['relevant'], data['relevant'])
        self.assertEqual(set(row['ranked']), {*queries, 'rg'})

    def test_direct_queries_hide_issue_and_fix_and_share_one_selector(self) -> None:
        config = replace(self.config, probes='suggested', context_lines=None, transient=False)
        for task in self.tasks:
            self.save(task, prepared(task, {'gold.py': []}))
        calls: list[list[str]] = []
        search = respond(lambda query: ['gold.py'] if query else [], calls)
        with (
            patch('benchmarks.issues.evaluate.ripgrep', return_value=['gold.py']) as grep,
            patch('benchmarks.issues.agent.suggest', side_effect=[['class User', 'register'], []]) as selector,
            patch(SEARCH, side_effect=search),
            redirect_stderr(io.StringIO()),
        ):
            run(config, self.tasks)
        self.assertEqual(selector.call_count, 2)
        self.assertTrue(all(call.args[0] == config.binary for call in selector.call_args_list))
        grep.assert_called_once()
        self.assertEqual(calls, [['class User', 'class User register']] * 2 + [['', '']] * 2)
        rows = {row['id']: row for row in read_jsonl(Row, config.output)}
        stats = summarize(rows)
        self.assertEqual(stats['tasks_with_probes'], 1)
        self.assertEqual(stats['queries']['first_probe']['recall'], 0.5)
        self.assertEqual(stats['given_probes']['literals']['recall'], 1.0)
        rows['issue-1']['ranked']['literals'].append('gold.py')
        with self.assertRaisesRegex(ValueError, 'inconsistent direct'):
            summarize(rows)

    def test_invalid_outputs_fail_before_writing(self) -> None:
        self.old_output.write_text('preserve')
        with self.assertRaises(FileExistsError):
            run(self.config, self.tasks)
        self.assertFalse(self.config.output.exists())
        with self.assertRaises(ValueError):
            run(replace(self.config, reference=(self.old_binary, self.config.output)), self.tasks)
        self.assertFalse(self.config.output.exists())
