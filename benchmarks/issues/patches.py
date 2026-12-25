"""Read old-side labels from a reference patch."""

import re
from collections.abc import Iterator

from benchmarks.issues.models import Labels, LineRange


def old_files(patch: str) -> Iterator[tuple[str, list[str]]]:
    """Yield each pre-existing file and its hunks, starting after the @@ - marker."""
    for section in ('\n' + patch).split('\ndiff --git ')[1:]:
        header, *hunks = section.split('\n@@ -')
        match = re.search(r'(?m)^--- a/(.+?)\t?$', header)
        if not match:
            continue  # /dev/null, rename-only and binary changes have no old text to localize.
        path = header[match.start(1) : match.end(1)]
        if any(part in ('', '..', '.') for part in path.split('/')):
            raise ValueError('invalid patch path')
        yield path, hunks


def targets(patch: str) -> Labels:
    """One old-side interval per hunk. Insertions use the adjacent line."""
    result: Labels = {}
    for path, hunks in old_files(patch):
        ranges = result.setdefault(path, [])
        for hunk in hunks:
            info, _, body = hunk.partition('\n')
            old = int(info.split()[0].split(',')[0])
            deleted = []
            insertion = None
            for line in body.splitlines():
                if line.startswith('-'):
                    deleted.append(old)
                if line.startswith((' ', '-')):
                    old += 1
                if line.startswith('+') and insertion is None:
                    insertion = max(1, old - 1)
            if deleted:
                ranges.append((deleted[0], deleted[-1]))
                continue
            if insertion is not None:
                ranges.append((insertion, insertion))
    return result


def edits(patch: str) -> Labels:
    """Split hunks into runs of consecutive edits, excluding the context between them."""
    result: Labels = {}
    for path, hunks in old_files(patch):
        blocks: list[LineRange] = result.setdefault(path, [])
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
