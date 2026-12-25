import pytest

from benchmarks.issues.models import Labels, Span
from benchmarks.issues.passages import MAX_BYTES, Budget, fixed_window, limits, score_spans, validate
from benchmarks.issues.patches import edits


def test_carry_unused_lines_to_later_hits() -> None:
    budget = Budget(3, None, 34)
    assert budget.limit() == 24
    budget.consume(1)
    assert budget.limit() == 26
    budget.consume(0)
    assert budget.limit() == 33
    with pytest.raises(ValueError, match='excerpt exceeds'):
        budget.consume(34)
    budget.consume(33)
    assert budget.limit() == 0


def test_context_budget_rounding_and_exhaustion() -> None:
    assert limits(3, 4) == [4, 4, 4]
    assert limits(10, None, 210) == [129, 48, 18, 7, 3, 1, 1, 1, 1, 1]
    assert limits(3, None, 2) == [1, 1, 0]
    assert limits(0, None, 10) == []
    for n in [1, 2, 7, 10, 21]:
        for total in [1, 2, 7, 21, 105, 210, 2**64 - 1]:
            shares = limits(n, None, total)
            assert sum(shares) == total
            assert sorted(shares, reverse=True) == shares
            assert sum(value > 0 for value in shares) == min(n, total)
    assert fixed_window(b'body', 0) is None
    validate(b'body', None, 0)
    with pytest.raises(ValueError, match='source line numbers'):
        validate(b'body', fixed_window(b'body', 1), 0)


@pytest.mark.parametrize('bad', [(0, None), (None, None), (3, 4), (None, -1)])
def test_invalid_budgets_rejected(bad: tuple[int | None, int | None]) -> None:
    with pytest.raises(ValueError, match='exactly one positive'):
        limits(3, *bad)


def test_unmodified_context_is_not_an_edit() -> None:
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
    assert blocks == {'model.py': [(13, 13), (15, 15), (29, 29)]}
    middle = Span(start=14, end=14, start_byte=7, end_byte=16)
    assert score_spans(['model.py'], [middle], blocks, 10)['hit'] == 0
    span = Span(start=13, end=15, start_byte=0, end_byte=21)
    scores = score_spans(['x', 'model.py'], [middle, span], blocks, 10)
    assert scores == {'hit': 1.0, 'mrr': 0.5, 'file_recall': 1, 'edit_recall': 2 / 3, 'bytes': 30, 'lines_used': 4}
    assert score_spans(['x', 'model.py'], [middle, span], blocks, 1)['hit'] == 0


@pytest.mark.parametrize(
    'text',
    [b'', b'\r\n', b'a\r\nb\r\nneedle', b'needle\nsecond\n', ('🌎' * 3000 + 'needle' + '\u03b1' * 3000).encode()],
)
@pytest.mark.parametrize('width', [1, 3, 21])
def test_byte_caps_clamping_and_crlf(text: bytes, width: int) -> None:
    span = fixed_window(text, width, ['needle'])
    validate(text, span, width)
    if b'needle' in text:
        assert span
        assert b'needle' in text[span.start_byte : span.end_byte]
        assert span.end_byte - span.start_byte <= MAX_BYTES


@pytest.mark.parametrize(('a', 'b'), [(0, 1), (0, 0), (-1, 2), (0, 8), (0, 7), (3, 6)])
def test_bad_predictions_rejected(a: int, b: int) -> None:
    text = '\u03b1\nnext'.encode()
    with pytest.raises(ValueError):
        validate(text, Span(start=1, end=1, start_byte=a, end_byte=b), 2)


def test_duplicate_ranked_files_rejected() -> None:
    blocks: Labels = {'x': [(1, 1)]}
    with pytest.raises(ValueError, match='one span per ranked file'):
        score_spans(['x', 'x'], [None, None], blocks, 2)
