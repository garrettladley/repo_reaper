"""Rank actual ripgrep output for a sequence of fixed strings under a fixed context budget."""
from collections import Counter
import json
import subprocess
import tempfile
import time

from passages import Budget, budget_args, edits, fixed_window, validate

CONTEXT = 3
RG = ['rg', '--no-config', '--encoding', 'none', '--threads=2', '--no-ignore',
      '--hidden', '--fixed-strings']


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
        command = [*RG, '--json', '-C', str(CONTEXT), '-e', word, '.']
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


def path_stream(root, literals, stream, timeout):
    """Search once with the union of all fixed strings. No arguments are shell-parsed."""
    if not literals:
        return set(), 0.0
    flags = [arg for word in literals for arg in ('-e', word)]
    start = time.perf_counter()
    result = subprocess.run([*RG, '-l', '-0', *flags, '.'], cwd=root, stdout=stream,
                            stderr=subprocess.PIPE, timeout=timeout)
    elapsed = time.perf_counter() - start
    if result.returncode not in (0, 1):
        raise RuntimeError(f'rg failed with {result.returncode}')
    stream.seek(0)
    fields = stream.read().split(b'\0')
    if fields.pop() or b'' in fields or bool(fields) != (result.returncode == 0):
        raise ValueError('incorrectly framed paths or status from rg')
    paths = {name.decode().removeprefix('./') for name in fields}
    stream.seek(0)
    return paths, elapsed


def evaluate(cache, root, task, data, binary, algo, timeout, lines, transport='lines', context_lines=None):
    binary = binary.resolve()
    query = data['queries']['issue']
    literals = data['literals']
    # Neither the fix nor the changed paths enter either command.
    with tempfile.TemporaryFile(dir=cache) as stream:
        # The separate JSON run supplies the independent count baseline and
        # checks that batching -e flags yields exactly the same file set.
        candidates, cumulative, count_seconds = replay(root, literals, stream, timeout)
        json_bytes = stream.seek(0, 2)
        stream.seek(0)
        rg_seconds = count_seconds
        flag = '--stdin'
        if transport == 'paths':
            stream.truncate(0)
            names, rg_seconds = path_stream(root, literals, stream, timeout)
            if names != set(candidates):
                raise ValueError('different candidate sets for JSON and path probes')
            flag = '--paths0'
        input_bytes = stream.seek(0, 2)
        stream.seek(0)
        cmd = [binary, flag, '--json', *budget_args(lines, context_lines), '--top-n', '10']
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
    budget = Budget(len(hits), lines, context_lines)
    for hit in hits:
        width = budget.limit()
        text = (root / hit['path']).read_bytes()
        if not width:
            if set(hit) - {'path', 'score'}:
                raise ValueError('unexpected excerpt with no line budget')
            budget.consume(None)
            spans.append(None)
            continue
        validate(text, hit, width)
        budget.consume(hit)
        if text[hit['start_byte']:hit['end_byte']].decode() != hit['content']:
            raise ValueError('reranker returned incorrect content')
        spans.append({k: hit[k] for k in ('start', 'end', 'start_byte', 'end_byte')})
    data.update(ranked={'agent': paths, 'count': candidates[:10]},
                candidates=len(candidates), candidate_hits=len(set(candidates) & data['relevant'].keys()),
                lines=lines, context_lines=context_lines,
                seconds=rg_seconds + rerank_seconds, rg_seconds=rg_seconds, rerank_seconds=rerank_seconds,
                candidate_counts=cumulative, context=CONTEXT, transport=transport,
                input_bytes=input_bytes, json_bytes=json_bytes, count_rg_seconds=count_seconds)
    if 'evidence' in task:
        return
    # A raw fixed string search starts with a single match plus its context.
    first = []
    budget = Budget(min(10, len(candidates)), lines, context_lines)
    for p in candidates[:10]:
        width = min(budget.limit(), 2 * CONTEXT + 1)
        span = fixed_window((root / p).read_bytes(), width, literals)
        budget.consume(span)
        first.append(span)
    data.update(edits=edits(task['patch']), windows={'agent': {'rr': spans}, 'count': {'rr': first}})
