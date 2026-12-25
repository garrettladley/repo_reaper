"""Check and score source excerpts against edit blocks, independently of the ranker."""
from bisect import bisect_right
from collections.abc import Sequence
from pathlib import Path
import re
from typing import Optional

from benchmarks.common.metrics import Scores
from benchmarks.issues.models import Labels, Span, Windows

MAX_BYTES = 4096


def budget_args(lines: Optional[int], context_lines: Optional[int]) -> list[str]:
    if context_lines is not None:
        return ['--context-lines', str(context_lines)]
    return ['--lines', str(lines)]


def line_count(span: Optional[Span]) -> int:
    return span['end'] - span['start'] + 1 if span is not None else 0


class Budget:
    """Independent oracle. Round the granted fraction up and charge only visible lines."""

    def __init__(self, hits: int, lines: Optional[int], context_lines: Optional[int] = None) -> None:
        if (lines is None) == (context_lines is None) or (lines or context_lines or 0) < 1:
            raise ValueError('expected exactly one positive passage budget')
        self.hits = hits
        self.lines = lines
        self.remaining = context_lines

    def limit(self) -> int:
        if not self.hits:
            return 0
        if self.remaining is None:
            return self.lines or 0
        extra = max(0, self.remaining - self.hits)
        share = (extra * (3 * self.hits + 2) + 5 * self.hits - 1) // (5 * self.hits)
        return min(self.remaining, 1 + share)

    def consume(self, used: int) -> None:
        if not self.hits or not 0 <= used <= self.limit():
            raise ValueError('excerpt exceeds available lines')
        if self.remaining is not None:
            self.remaining -= used
        self.hits -= 1


def limits(hits: int, lines: Optional[int], context_lines: Optional[int] = None) -> list[int]:
    """Quotas for a ranking whose excerpts each use all available lines."""
    budget = Budget(hits, lines, context_lines)
    quotas = []
    for _ in range(hits):
        quotas.append(budget.limit())
        budget.consume(quotas[-1])
    return quotas


def validate(text: bytes, predicted: Optional[Span], lines: int) -> None:
    """Check claimed offsets against original bytes, including partial UTF-8 lines."""
    if predicted is None:
        if text and lines:
            raise ValueError('missing source span')
        return
    a, b = predicted['start_byte'], predicted['end_byte']
    if not (0 <= a < b <= len(text) and b - a <= MAX_BYTES):
        raise ValueError('invalid source range')
    text[a:b].decode('utf8')
    start = 1 + text.count(b'\n', 0, a)
    end = 1 + text.count(b'\n', 0, b - 1)
    if (start, end) != (predicted['start'], predicted['end']) or end - start >= lines:
        raise ValueError('source line numbers do not match bytes')


def fixed_window(text: bytes, lines: int, literals: Sequence[str] = ()) -> Optional[Span]:
    """First matching line, centered within the same line and byte limits. Fall back to header."""
    if not text or not lines:
        return None
    anchor = min((at for word in literals if (at := text.find(word.encode())) >= 0), default=0)
    offsets = [0]
    offsets.extend(m.end() for m in re.finditer(b'\n', text))
    if offsets[-1] != len(text):
        offsets.append(len(text))
    lines = min(lines, len(offsets) - 1)
    middle = bisect_right(offsets, anchor) - 1
    first = min(max(0, middle - lines // 2), len(offsets) - 1 - lines)
    a, b = offsets[first], offsets[first + lines]
    if b - a > MAX_BYTES:
        a = min(max(anchor - MAX_BYTES // 2, a), b - MAX_BYTES)
        b = a + MAX_BYTES
        while text[a] & 0xc0 == 0x80:
            a += 1
        while b < len(text) and text[b] & 0xc0 == 0x80:
            b -= 1
    return dict(start=bisect_right(offsets, a), end=bisect_right(offsets, b - 1),
                start_byte=a, end_byte=b)


def score_spans(paths: Sequence[str], spans: Sequence[Optional[Span]], blocks: Labels, k: int) -> Scores:
    """One budgeted span per unique file. Report macro averages at the task level."""
    if len(paths) != len(spans) or len(paths) != len(set(paths)):
        raise ValueError('expected one span per ranked file')
    hit_files = hit_blocks = size = lines_used = 0
    first = None
    for rank, (path, span) in enumerate(zip(paths[:k], spans[:k]), 1):
        if span is None:
            continue
        size += span['end_byte'] - span['start_byte']
        lines_used += line_count(span)
        hits = sum(lo <= span['end'] and span['start'] <= hi for lo, hi in blocks.get(path, []))
        if hits:
            first = first or rank
            hit_files += 1
            hit_blocks += hits
    count = sum(map(len, blocks.values()))
    if not count:
        raise ValueError('unlabeled issue')
    return dict(hit=float(first is not None), mrr=1 / first if first else 0.0,
                file_recall=hit_files / len(blocks), edit_recall=hit_blocks / count,
                bytes=size, lines_used=lines_used)


def windows(rows: list[list[Optional[Span]]], ranked: dict[str, list[str]], root: Path,
            literals: Sequence[str], lines: Optional[int], context_lines: Optional[int]) -> Windows:
    """Validate predicted spans and select the header and literal controls for the same files."""
    if len(rows) != len(ranked):
        raise ValueError('passage count differs from query count')
    by_file: dict[str, bytes] = {}
    by_width: dict[tuple[str, str, int], Optional[Span]] = {}
    result: Windows = {}
    for (query, paths), spans in zip(ranked.items(), rows):
        if len(spans) != len(paths):
            raise ValueError('passage count differs from file count')
        ranked_budget = Budget(len(paths), lines, context_lines)
        controls = {name: Budget(len(paths), lines, context_lines) for name in ('head', 'first')}
        selection: dict[str, list[Optional[Span]]] = {'rr': spans, 'head': [], 'first': []}
        for path, span in zip(paths, spans):
            if path not in by_file:
                source = (root / path).resolve()
                if root.resolve() not in source.parents:
                    raise ValueError('predicted path outside corpus')
                by_file[path] = source.read_bytes()
            text = by_file[path]
            validate(text, span, ranked_budget.limit())
            ranked_budget.consume(line_count(span))
            for name, budget in controls.items():
                key = path, name, budget.limit()
                if key not in by_width:
                    by_width[key] = fixed_window(text, key[2], literals if name == 'first' else ())
                selection[name].append(by_width[key])
                budget.consume(line_count(by_width[key]))
        result[query] = selection
    return result
