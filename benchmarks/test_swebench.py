import argparse
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from swebench import PER_REPO, cohort, evaluation_tree, run, session, task_dir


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
                                       probes='fixed', transport='lines', transient=True, resume=False)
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

    def test_paired_runs_reuse_one_tree_and_resume_partial_pairs(self):
        seen = []

        def prepare(cache, task, dest):
            dest.mkdir()
            (dest / 'id').write_text(task['id'])

        def evaluate(cache, task, binary, algo, timeout, lines, pipeline, strategy, transport, total, dest):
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
            self.args.binary.write_bytes(b'different')
            with self.assertRaises(ValueError):
                run(self.args, self.tasks)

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
