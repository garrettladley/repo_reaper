"""Source localization against old-side change blocks, independent of the ranker."""
from bisect import bisect_right
import re


MAX_BYTES = 4096


def budget_args(lines, context_lines):
    if context_lines is not None:
        return ['--context-lines', str(context_lines)]
    return ['--lines', str(lines)]


def limits(hits, lines, context_lines=None):
    """Compute independent cumulative allocations from the normalized weight sum."""
    if (lines is None) == (context_lines is None) or (lines or context_lines or 0) < 1:
        raise ValueError('expected exactly one positive passage budget')
    if lines is not None:
        return [lines] * hits
    if not hits:
        return []
    if context_lines < hits:
        return [1] * context_lines + [0] * (hits - context_lines)

    def used(r):
        # The first r positions carry r/(r+1) of the infinite series.
        numerator = (context_lines - hits) * r * (hits + 1)
        denominator = hits * (r + 1)
        return r + (numerator + denominator - 1) // denominator

    return [used(i + 1) - used(i) for i in range(hits)]


def edits(patch):
    """Split hunks into actual runs of edits. Never count intervening context as a hit."""
    result = {}
    for section in re.split(r'(?m)^diff --git ', patch)[1:]:
        header, *hunks = re.split(r'(?m)^@@ -', section)
        match = re.search(r'(?m)^--- a/(.+?)\t?$', header)
        if not match:
            continue
        path = match[1]
        blocks = result.setdefault(path, [])
        for hunk in hunks:
            info, _, body = hunk.partition('\n')
            first, *count = info.split()[0].split(',')
            line = int(first)
            if count == ['0']:
                line += 1  # a zero-length range is the line *before* the insertion
            start = None
            for raw in [*body.split('\n'), '']:
                if raw.startswith('\\'):
                    continue
                if raw.startswith(('-', '+')):
                    if start is None:
                        start = line
                    if raw.startswith('-'):
                        line += 1
                    continue
                if start is not None:
                    if start == line:
                        anchor = max(1, line - 1)
                        blocks.append((anchor, anchor))
                    else:
                        blocks.append((start, line - 1))
                    start = None
                if raw.startswith(' '):
                    line += 1
    return {path: ranges for path, ranges in result.items() if ranges}


def validate(text, predicted, lines):
    """Check claimed offsets against original bytes, including partial UTF-8 lines."""
    if (not text or not lines) and predicted is None:
        return
    if predicted is None:
        raise ValueError('missing source span')
    a, b = predicted['start_byte'], predicted['end_byte']
    if not (0 <= a < b <= len(text) and b - a <= MAX_BYTES):
        raise ValueError('invalid source range')
    text[a:b].decode('utf8')
    start = 1 + text.count(b'\n', 0, a)
    end = 1 + text.count(b'\n', 0, b - 1)
    if (start, end) != (predicted['start'], predicted['end']) or end - start >= lines:
        raise ValueError('source line numbers do not match bytes')


def fixed_window(text, lines, literals=()):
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


def score_spans(paths, spans, blocks, k):
    """One budgeted span per unique file. Report macro averages at the task level."""
    if len(paths) != len(spans) or len(paths) != len(set(paths)):
        raise ValueError('expected one span per ranked file')
    hit_files = hit_blocks = size = lines_used = 0
    first = None
    for rank, (path, span) in enumerate(zip(paths[:k], spans[:k]), 1):
        if span is None:
            continue
        size += span['end_byte'] - span['start_byte']
        lines_used += span['end'] - span['start'] + 1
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


def attach(rows, ranked, root, data, task, lines, context_lines=None):
    blocks = edits(task['patch'])
    if set(blocks) != set(data['relevant']):
        raise ValueError('different file and edit targets')
    if len(rows) != len(data['queries']):
        raise ValueError('passage count differs from query count')
    by_file = {}
    by_width = {}
    selections = {}
    for query, spans in zip(data['queries'], rows):
        paths = ranked[query]
        if len(spans) != len(paths):
            raise ValueError('passage count differs from file count')
        head, first = [], []
        for path, span, width in zip(paths, spans, limits(len(paths), lines, context_lines)):
            if path not in by_file:
                source = (root / path).resolve()
                if root.resolve() not in source.parents:
                    raise ValueError('predicted path outside corpus')
                by_file[path] = source.read_bytes()
            text = by_file[path]
            validate(text, span, width)
            if (path, width) not in by_width:
                by_width[path, width] = fixed_window(text, width), fixed_window(text, width, data['literals'])
            a, b = by_width[path, width]
            head.append(a)
            first.append(b)
        selections[query] = {'rr': spans, 'head': head, 'first': first}
    data.update(lines=lines, context_lines=context_lines, edits=blocks, windows=selections)
