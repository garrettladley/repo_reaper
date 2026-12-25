import math
import shutil
import tempfile
import unittest
from pathlib import Path

from benchmarks.common.data import decode
from benchmarks.common.metrics import metrics
from benchmarks.issues.models import Row, Span
from benchmarks.issues.patches import targets
from benchmarks.issues.queries import ripgrep, searches
from benchmarks.issues.report import summarize
from benchmarks.tests.support import changed, issue_row


class RetrievalTest(unittest.TestCase):
    def test_old_side_hunks_and_no_files_created_by_fix(self) -> None:
        patch = """diff --git a/src/a file.rb b/src/a file.rb
--- a/src/a file.rb
+++ b/src/a file.rb
@@ -7,4 +7,3 @@
 before
-deleted
--- a/literal
+new
 after
@@ -30,2 +29,3 @@
 before
+inserted
 after
diff --git a/new b/new
--- /dev/null
+++ b/new
@@ -0,0 +1 @@
+only in fix
"""
        self.assertEqual(targets(patch), {'src/a file.rb': [(8, 9), (30, 30)]})

    def test_query_derivation_is_stable_and_uses_issue_literals(self) -> None:
        issue = 'Report failure in `readPacket`\nDATA_PATH, flag_set and readPacket()'
        queries, literals = searches(issue)
        self.assertEqual(queries['issue'], issue)
        self.assertEqual(literals, ['readPacket', 'DATA_PATH', 'flag_set'])
        self.assertEqual(queries['literals'], ' '.join(literals))

    @unittest.skipUnless(shutil.which('rg'), 'needs ripgrep')
    def test_rg_is_literal_and_breaks_ties_by_path(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            for path, content in [('c', 'a.b'), ('a\nx', 'a.b'), ('d', 'axb'), ('b', 'a.b a.b')]:
                (Path(work) / path).write_text(content)
            self.assertEqual(ripgrep(Path(work), ['a.b']), ['b', 'a\nx', 'c'])
            self.assertEqual(ripgrep(Path(work), ['missing']), [])

    def test_f1_uses_fixed_cutoff_and_multiple_gold_files(self) -> None:
        score = metrics(['x', 'a', 'b'], ['a', 'b'], 2)
        self.assertEqual(score['recall'], 0.5)
        self.assertEqual(score['f1'], 0.5)
        self.assertEqual(score['map'], 0.25)
        self.assertEqual(metrics([], ['a'], 5)['f1'], 0)
        self.assertAlmostEqual(metrics(['a'], ['a'], 10)['f1'], 2 / 11)

    def test_unpaired_comparison_fails(self) -> None:
        with self.assertRaises(ValueError):
            summarize({'task': issue_row({'issue': []})}, {})

    def test_probe_comparisons_require_identical_issue_and_transport(self) -> None:
        row = changed(
            issue_row({'agent': ['a'], 'count': []}),
            mode='agent',
            query_hash='new',
            issue_hash='issue',
            context=3,
            transport='paths',
            rg_seconds=0.2,
            rerank_seconds=0.8,
            candidate_counts=[1],
        )
        old = changed(row, query_hash='old')
        with self.assertRaises(ValueError):
            summarize({'x': row}, {'x': old})
        result = summarize({'x': row}, {'x': old}, compare_probes=True)
        self.assertEqual(result['changed_sessions'], 1)
        changes: list[dict[str, object]] = [
            {'context': 2},
            {'transport': 'lines'},
            {'issue_hash': 'other'},
            {'mode': 'run'},
            {'issue_hash': None},
            {'base': 'other'},
            {'corpus_policy': 'other'},
        ]
        for change in changes:
            with self.assertRaises(ValueError):
                summarize({'x': row}, {'x': changed(old, **change)}, compare_probes=True)

    def test_edit_recall_pairs_spans_and_checks_labels_and_budget(self) -> None:
        def sample(line: int) -> Row:
            span = Span(start=line, end=line, start_byte=line, end_byte=line + 1)
            return changed(
                issue_row({'issue': ['a']}), edits={'a': [(1, 2)]}, lines=21, windows={'issue': {'rr': [span]}}
            )

        rows, old = {'x': sample(2)}, {'x': sample(3)}
        result = decode(dict[str, object], summarize(rows, old)['passages']['queries']['issue']['rr_vs_baseline'])
        self.assertEqual(result['edit_recall_delta_ci95'], [1, 1])
        self.assertEqual((result['wins'], result['losses']), (1, 0))
        changes: list[dict[str, object]] = [{'lines': 20}, {'edits': {'a': [(2, 3)]}}]
        for change in changes:
            with self.assertRaises(ValueError):
                summarize(rows, {'x': changed(sample(3), **change)})
        shared = {'x': changed(sample(2), lines=None, context_lines=210)}
        with self.assertRaises(ValueError):
            summarize(shared, old)
        summary = summarize(shared, old, compare_allocation=True)['passages']['queries']['issue']
        self.assertEqual(summary['short_rankings'], 1)
        self.assertEqual(decode(dict[str, object], summary['baseline'])['edit_recall'], 0)
        changes = [{'lines': 22}, {'ranked': {'issue': ['b']}}]
        for change in changes:
            with self.assertRaises(ValueError):
                summarize(shared, {'x': changed(sample(3), **change)}, compare_allocation=True)
        with self.assertRaises(ValueError):
            summarize(shared, old, 5, compare_allocation=True)
        del old['x']['windows']
        with self.assertRaises(ValueError):
            summarize(shared, old, compare_allocation=True)
        self.assertNotIn('rr_vs_baseline', summarize(rows, old)['passages']['queries']['issue'])

    def test_repo_weighting_and_pairing_by_task_id(self) -> None:
        def case(repo: str, ranking: list[str]) -> Row:
            return issue_row({'issue': ranking}, repo)

        rows = {'one': case('big', ['a']), 'two': case('big', ['a']), 'three': case('small', [])}
        baseline = {key: case(rows[key]['repo'], []) for key in reversed(rows)}
        summary = summarize(rows, baseline, 1)['queries']['issue']
        self.assertAlmostEqual(decode(float, summary['recall']), 2 / 3)
        self.assertAlmostEqual(decode(float, summary['ndcg_delta']), 2 / 3)
        repo_mean = decode(dict[str, object], summary['repo_mean'])
        self.assertEqual(repo_mean['recall'], 0.5)
        self.assertEqual(repo_mean['recall_delta'], 0.5)
        self.assertEqual(repo_mean['map_delta_ci95'], [0, 1])
        self.assertEqual(repo_mean['wins'], 1)
        self.assertEqual(summary['wins'], 2)
        self.assertEqual(summary['f1_delta_ci95'], [0, 1])
        rows['one']['binary'] = 'other'
        with self.assertRaises(ValueError):
            summarize(rows, baseline)
        rows['one'] = case('big', ['a', 'a'])
        with self.assertRaises(ValueError):
            summarize(baseline, rows)

    def test_positions_are_not_compacted_or_credited_twice(self) -> None:
        partial = metrics(['a', 'a', 'b'], ['a', 'b', 'b'], 2)
        self.assertEqual(partial['precision'], 0.5)
        self.assertEqual(partial['recall'], 0.5)
        self.assertAlmostEqual(partial['ndcg'], 1 / (1 + 1 / math.log2(3)))
        full = metrics(['a', 'a', 'b'], ['a', 'b'], 3)
        self.assertAlmostEqual(full['ndcg'], 1.5 / (1 + 1 / math.log2(3)))
        self.assertEqual(metrics(['a'], ['a', 'b'], 1)['ndcg'], 1)
        self.assertEqual(metrics([], ['a'], 1)['ndcg'], 0)
        invalid: list[tuple[int, list[str]]] = [(0, ['a']), (1, [])]
        for k, gold in invalid:
            with self.assertRaises(ValueError):
                metrics(['a'], gold, k)
