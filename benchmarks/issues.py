"""Query synthesis takes issue text only. Labels are a separate pass over the fix."""
from collections import Counter
import math
import re
import subprocess


def searches(issue, *, formats=False):
    title = next(line.strip(' #\t') for line in issue.splitlines() if line.strip(' #\t'))
    words = re.findall(r'[^\W\d]\w{2,}', issue)
    counts = Counter(words)

    def priority(word):
        shaped = '_' in word or bool(re.search('[a-z][A-Z]|[A-Za-z][0-9]', word))
        quoted = f'`{word}`' in issue or f'{word}(' in issue
        return (shaped or quoted, word in title, quoted, shaped, min(counts[word], 4),
                min(len(word), 32))

    # Preserve order of first mention for equal weights. Avoid shell or regex interpolation.
    literals = sorted((w for w in counts if len(w) <= 64), key=priority, reverse=True)[:3]
    if not literals:
        literals = [title[:64]]
    queries = {
        'title': title,
        'literals': ' '.join(literals),
        'issue': issue,
    }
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


def ripgrep(root, literals):
    """Reproducible OR of agent-like grep searches. Count ranking is our baseline."""
    args = ['rg', '--no-config', '--threads=2', '--no-ignore', '--hidden', '--count-matches',
            '--null', '--fixed-strings', '--with-filename']
    for literal in literals:
        args.extend(['-e', literal])
    process = subprocess.run([*args, '.'], cwd=root, stdout=subprocess.PIPE)
    if process.returncode not in (0, 1):
        raise RuntimeError(f'rg failed with exit {process.returncode}')
    counts = {}
    data = process.stdout
    offset = 0
    while offset < len(data):
        end = data.index(b'\0', offset)
        line_end = data.index(b'\n', end)
        path = data[offset:end].decode().removeprefix('./')
        counts[path] = int(data[end + 1:line_end])
        offset = line_end + 1
    return sorted(counts, key=lambda p: (-counts[p], p))


def targets(patch):
    """Old file paths with one old-side interval per hunk. Insertions use the adjacent line."""
    result = {}
    for section in re.split(r'(?m)^diff --git ', patch)[1:]:
        header, *hunks = re.split(r'(?m)^@@ -', section)
        match = re.search(r'(?m)^--- a/(.+?)\t?$', header)
        if not match:
            continue  # /dev/null, rename-only and binary changes have no old text to localize.
        path = match[1]
        if any(part in ('', '..', '.') for part in path.split('/')):
            raise ValueError('invalid patch path')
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
            elif insertion is not None:
                ranges.append((insertion, insertion))
    return result


def metrics(ranked, relevant, k):
    if k <= 0 or not relevant:
        raise ValueError('expected positive cutoff and at least one target')
    remaining = set(relevant)
    gold = len(remaining)
    hits = []
    for rank, path in enumerate(ranked[:k], 1):
        if path in remaining:
            hits.append(rank)
            remaining.remove(path)
    def gain(ranks):
        return sum(1 / math.log2(rank + 1) for rank in ranks)
    return {
        'hit': float(bool(hits)), 'precision': len(hits) / k, 'recall': len(hits) / gold,
        'f1': 2 * len(hits) / (k + gold),
        'mrr': 1 / hits[0] if hits else 0.0,
        'map': sum(n / rank for n, rank in enumerate(hits, 1)) / gold,
        'ndcg': gain(hits) / gain(range(1, min(k, gold) + 1)),
    }
