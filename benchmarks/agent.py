"""Rank actual ripgrep output for a sequence of fixed strings under a fixed context budget."""
from collections import Counter
import json
import subprocess
import tempfile
import time

from passages import edits, fixed_window, validate

CONTEXT = 3


def suggest(binary, issue, timeout):
    """Ask the CLI for literals using only the raw issue."""
    result = subprocess.run([binary, '--suggest', '--json', '-n3', '--', issue],
                            stdout=subprocess.PIPE, timeout=timeout)
    if result.returncode not in (0, 1):
        raise RuntimeError(f'suggestion failed with {result.returncode}')
    words = json.loads(result.stdout)
    if (not isinstance(words, list) or len(words) > 3
            or any(not isinstance(word, str) or not word or len(word) > 64
                   or any(c in word for c in '\x00\r\n') for word in words)
            or len(set(words)) != len(words)
            or bool(words) != (result.returncode == 0)):
        raise ValueError('invalid suggested search strings')
    return words


def replay(root, literals, stream, timeout):
    """Execute one independent fixed-string command per literal without shell interpolation."""
    counts = Counter()
    steps = []
    seconds = 0.0
    for word in literals:
        command = ['rg', '--no-config', '--encoding', 'none', '--threads=2', '--no-ignore',
                   '--hidden', '--json', '--fixed-strings', '-C', str(CONTEXT), '-e', word, '.']
        start = time.perf_counter()
        result = subprocess.run(command, cwd=root, stdout=stream, stderr=subprocess.PIPE, timeout=timeout)
        seconds += time.perf_counter() - start
        if result.returncode not in (0, 1):
            raise RuntimeError(f'rg failed with {result.returncode}')
        steps.append(stream.tell())

    stream.seek(0)
    cumulative = []
    for end in steps:
        while stream.tell() < end:
            event = json.loads(stream.readline())
            if event['type'] == 'match':
                data = event['data']
                path = data['path']['text'].removeprefix('./')
                counts[path] += len(data['submatches'])
        cumulative.append(len(counts))
    # Force an OS-level rewind too, even when the entire stream fits in the read buffer.
    stream.seek(0, 2)
    stream.seek(0)
    return sorted(counts, key=lambda p: (-counts[p], p)), cumulative, seconds


def evaluate(cache, root, task, data, binary, algo, timeout, lines):
    binary = binary.resolve()
    query = data['queries']['issue']
    literals = data['literals']
    # Neither the fix nor the changed paths enter either command.
    with tempfile.TemporaryFile(dir=cache) as stream:
        candidates, cumulative, rg_seconds = replay(root, literals, stream, timeout)
        cmd = [binary, '--stdin', '--json', '--lines', str(lines), '--top-n', '10']
        if algo:
            cmd.extend(['--ranking-algorithm', algo])
        start = time.perf_counter()
        result = subprocess.run([*cmd, '--', query], cwd=root, stdin=stream, stdout=subprocess.PIPE,
                                timeout=timeout)
        rerank_seconds = time.perf_counter() - start
        if result.returncode not in (0, 1):
            raise RuntimeError(f'pipeline failed with {result.returncode}')
    hits = json.loads(result.stdout)
    if bool(hits) != (result.returncode == 0):
        raise ValueError('inconsistent pipeline status')
    paths = [hit['path'] for hit in hits]
    if len(paths) > 10 or len(paths) != len(set(paths)) or not set(paths).issubset(candidates):
        raise ValueError('reranking introduced duplicate, extra or unknown candidates')
    spans = []
    for hit in hits:
        text = (root / hit['path']).read_bytes()
        validate(text, hit, lines)
        if text[hit['start_byte']:hit['end_byte']].decode() != hit['content']:
            raise ValueError('reranker returned incorrect content')
        spans.append({k: hit[k] for k in ('start', 'end', 'start_byte', 'end_byte')})
    # A raw fixed string search starts with a single match plus its context.
    first = [fixed_window((root / p).read_bytes(), min(lines, 2 * CONTEXT + 1), literals)
             for p in candidates[:10]]
    data.update(ranked={'agent': paths, 'count': candidates[:10]},
                candidates=len(candidates), candidate_hits=len(set(candidates) & data['relevant'].keys()),
                lines=lines, edits=edits(task['patch']), windows={'agent': {'rr': spans}, 'count': {'rr': first}},
                seconds=rg_seconds + rerank_seconds, rg_seconds=rg_seconds, rerank_seconds=rerank_seconds,
                candidate_counts=cumulative, context=CONTEXT)
