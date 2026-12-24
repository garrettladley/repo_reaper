import unittest
from pathlib import Path
import shutil
import tempfile

from issues import metrics, searches, targets, ripgrep
from report import summarize


class RetrievalTest(unittest.TestCase):
    def test_old_side_hunks_and_no_files_created_by_fix(self):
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

    def test_query_derivation_is_stable_and_uses_issue_literals(self):
        issue = 'Report failure in `readPacket`\nDATA_PATH, flag_set and readPacket()'
        queries, literals = searches(issue)
        self.assertEqual(queries['issue'], issue)
        self.assertEqual(literals, ['readPacket', 'DATA_PATH', 'flag_set'])
        self.assertEqual(queries['literals'], ' '.join(literals))

    @unittest.skipUnless(shutil.which('rg'), 'needs ripgrep')
    def test_rg_is_literal_and_breaks_ties_by_path(self):
        with tempfile.TemporaryDirectory() as work:
            for path, content in [('c', 'a.b'), ('a\nx', 'a.b'), ('d', 'axb'), ('b', 'a.b a.b')]:
                (Path(work) / path).write_text(content)
            self.assertEqual(ripgrep(work, ['a.b']), ['b', 'a\nx', 'c'])
            self.assertEqual(ripgrep(work, ['missing']), [])

    def test_f1_uses_fixed_cutoff_and_multiple_gold_files(self):
        score = metrics(['x', 'a', 'b'], ['a', 'b'], 2)
        self.assertEqual(score['recall'], 0.5)
        self.assertEqual(score['f1'], 0.5)
        self.assertEqual(score['map'], 0.25)
        self.assertEqual(metrics([], ['a'], 5)['f1'], 0)
        self.assertAlmostEqual(metrics(['a'], ['a'], 10)['f1'], 2 / 11)

    def test_unpaired_comparison_fails(self):
        with self.assertRaises(ValueError):
            summarize({'task': {}}, {})


if __name__ == '__main__':
    unittest.main()
