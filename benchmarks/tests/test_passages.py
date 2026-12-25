import unittest

from benchmarks.issues.models import Labels, Span
from benchmarks.issues.passages import MAX_BYTES, Budget, fixed_window, limits, score_spans, validate
from benchmarks.issues.patches import edits


class PassageTest(unittest.TestCase):
    def test_carry_unused_lines_to_later_hits(self) -> None:
        budget = Budget(3, None, 34)
        self.assertEqual(budget.limit(), 24)
        budget.consume(1)
        self.assertEqual(budget.limit(), 26)
        budget.consume(0)
        self.assertEqual(budget.limit(), 33)
        with self.assertRaises(ValueError):
            budget.consume(34)
        budget.consume(33)
        self.assertEqual(budget.limit(), 0)

    def test_context_budget_rounding_and_exhaustion(self) -> None:
        self.assertEqual(limits(3, 4), [4, 4, 4])
        self.assertEqual(limits(10, None, 210), [129, 48, 18, 7, 3, 1, 1, 1, 1, 1])
        self.assertEqual(limits(3, None, 2), [1, 1, 0])
        self.assertEqual(limits(0, None, 10), [])
        for n in [1, 2, 7, 10, 21]:
            for total in [1, 2, 7, 21, 105, 210, 2**64 - 1]:
                shares = limits(n, None, total)
                self.assertEqual(sum(shares), total)
                self.assertEqual(sorted(shares, reverse=True), shares)
                self.assertEqual(sum(value > 0 for value in shares), min(n, total))
        for bad in [(0, None), (None, None), (3, 4), (None, -1)]:
            with self.assertRaises(ValueError):
                limits(3, *bad)
        self.assertIsNone(fixed_window(b'body', 0))
        validate(b'body', None, 0)
        with self.assertRaises(ValueError):
            validate(b'body', fixed_window(b'body', 1), 0)

    def test_unmodified_context_is_not_an_edit(self) -> None:
        patch = """diff --git a/model.py b/model.py
--- a/model.py
+++ b/model.py
@@ -12,5 +12,4 @@
 line 12
-old
+new
 middle
-old
 end
@@ -29,0 +29,1 @@
+more"""
        blocks = edits(patch)
        self.assertEqual(blocks, {'model.py': [(13, 13), (15, 15), (29, 29)]})
        middle = Span(start=14, end=14, start_byte=7, end_byte=16)
        self.assertEqual(score_spans(['model.py'], [middle], blocks, 10)['hit'], 0)
        span = Span(start=13, end=15, start_byte=0, end_byte=21)
        scores = score_spans(['x', 'model.py'], [middle, span], blocks, 10)
        self.assertEqual(
            scores, {'hit': 1.0, 'mrr': 0.5, 'file_recall': 1, 'edit_recall': 2 / 3, 'bytes': 30, 'lines_used': 4}
        )
        self.assertEqual(score_spans(['x', 'model.py'], [middle, span], blocks, 1)['hit'], 0)

    def test_byte_caps_clamping_and_crlf(self) -> None:
        for text in [
            b'',
            b'\r\n',
            b'a\r\nb\r\nneedle',
            b'needle\nsecond\n',
            ('🌎' * 3000 + 'needle' + '\u03b1' * 3000).encode(),
        ]:
            for width in [1, 3, 21]:
                span = fixed_window(text, width, ['needle'])
                validate(text, span, width)
                if b'needle' in text:
                    assert span
                    self.assertIn(b'needle', text[span['start_byte'] : span['end_byte']])
                    self.assertLessEqual(span['end_byte'] - span['start_byte'], MAX_BYTES)

    def test_bad_predictions_rejected(self) -> None:
        text = '\u03b1\nnext'.encode()
        for a, b in [(0, 1), (0, 0), (-1, 2), (0, 8), (0, 7), (3, 6)]:
            with self.assertRaises(ValueError):
                validate(text, Span(start=1, end=1, start_byte=a, end_byte=b), 2)
        with self.assertRaises(ValueError):
            blocks: Labels = {'x': [(1, 1)]}
            score_spans(['x', 'x'], [None, None], blocks, 2)
