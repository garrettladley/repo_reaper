"""Derive searches from issue text only. Labels never enter this module."""

import re
import subprocess
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from benchmarks.common.process import check_search


def searches(issue: str, *, formats: bool = False) -> tuple[dict[str, str], list[str]]:
    title = next(line.strip(' #\t') for line in issue.splitlines() if line.strip(' #\t'))
    counts = Counter(match[0] for match in re.finditer(r'[^\W\d]\w{2,}', issue))

    def priority(word: str) -> tuple[bool, bool, bool, bool, int, int]:
        shaped = '_' in word or bool(re.search('[a-z][A-Z]|[A-Za-z][0-9]', word))
        quoted = f'`{word}`' in issue or f'{word}(' in issue
        return (shaped or quoted, word in title, quoted, shaped, min(counts[word], 4), min(len(word), 32))

    # Preserve order of first mention for equal weights.
    literals = sorted((w for w in counts if len(w) <= 64), key=priority, reverse=True)[:3]
    if not literals:
        literals = [title[:64]]
    queries = {'title': title, 'literals': ' '.join(literals), 'issue': issue}
    if formats:
        # Paired observations of this issue. No target paths or project metadata.
        queries.update(
            request='Find the code relevant to this issue:\n\n' + issue,
            markdown='## Summary\n\n' + issue,
            tagged='<issue>\n' + issue + '\n</issue>',
            subject='Subject: ' + issue,
            collapsed=' '.join(issue.split()),
        )
    return queries, literals


def ripgrep(root: Path, literals: Sequence[str]) -> list[str]:
    """Rank the OR of agent-like fixed-string searches by match count, then path."""
    flags = [arg for literal in literals for arg in ('-e', literal)]
    process = subprocess.run(
        [
            'rg',
            '--no-config',
            '--threads=2',
            '--no-ignore',
            '--hidden',
            '--count-matches',
            '--null',
            '--fixed-strings',
            '--with-filename',
            *flags,
            '.',
        ],
        cwd=root,
        stdout=subprocess.PIPE,
        check=False,
    )
    check_search(process, 'rg')
    counts = {}
    data = process.stdout
    offset = 0
    while offset < len(data):
        end = data.index(b'\0', offset)
        line_end = data.index(b'\n', end)
        counts[data[offset:end].decode().removeprefix('./')] = int(data[end + 1 : line_end])
        offset = line_end + 1
    return by_count(counts)


def by_count(counts: dict[str, int]) -> list[str]:
    return sorted(counts, key=lambda path: (-counts[path], path))
