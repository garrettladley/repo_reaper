"""Offline RepoQA retrieval adapter for the 2024-06-23 release.

    uv run --locked -m benchmarks.public.repoqa prepare DATA.json.gz CACHE [--order IDS.json] > tasks.jsonl
    uv run --locked -m benchmarks.public.repoqa score CACHE < results.jsonl > scores.jsonl

Prepare emits {id, language, root, query}. Search only the given root. Preserve
the release order or supply a JSON permutation of all task IDs. Optional --pins
accepts {sources: {scope: sha256}, queries: {id: sha256}} for independent checks.
Both commands accept --ids FILE (JSON array) or repeated --language NAME to
select output in task order. Prepare always caches the full release.

Submit one JSON object per line with id, status (complete by default, incomplete
for partial results, error for failure) and ranked results. Each passage has
path (relative or absolute under root), start and end (one-based, inclusive)
and content. Missing and failed searches score zero. Scores follow task order,
with overall and per-language summaries on stderr. Scoring requires tiktoken
with o200k_base already cached locally.

Rank distinct files in the first 50 passages. Charge each unique source line
in arrival order, including whitespace and its LF if present. A line exceeding
a budget ends that prefix. Coverage counts distinct target lines, including
blank ones. Half requires at least 50% and full requires every line.
"""

import gzip
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Sequence
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import typer

from benchmarks.common.cli import emit, fail, group
from benchmarks.common.data import Record, decode, dumps, json_sha256, parse_json, read_json, sha256

BUDGETS = (2000, 8000)
PASSAGES = 50
Files = dict[str, str]
Status = Literal['complete', 'incomplete', 'error']
TokenCounter = Callable[[str], int]


class Task(Record):
    id: str
    language: str
    root: str
    query: str
    path: str
    start: int
    end: int


class Request(Record):
    """The only fields that a search may read."""

    id: str
    language: str
    query: str
    root: str


class Needle(Record):
    """A target function, located by lines or by bytes depending on the release."""

    path: str
    description: str
    start_line: int | None = None
    end_line: int | None = None
    start_byte: int | None = None
    end_byte: int | None = None


class Repository(Record):
    repo: str
    content: Files
    needles: list[Needle]


class Pins(Record):
    sources: dict[str, str]
    queries: dict[str, str]


class Snapshot(Record):
    root: str
    sha256: str


class Manifest(Record):
    dataset_sha256: str
    queries_sha256: str
    repositories: list[Snapshot]


class Passage(Record):
    path: str
    start: int
    end: int
    content: str


class Prediction(Record):
    """One submitted search. Results are checked passage by passage while scoring."""

    id: str
    status: Status = 'complete'
    results: list[object] | None = None


class Coverage(Record):
    tokens: int
    coverage: float
    half: bool
    full: bool


class Score(Record):
    dataset: str
    id: str
    language: str
    status: Status
    rank: int | None
    hits: dict[str, Coverage]


class Aggregate(Record):
    n: int
    statuses: dict[str, int]
    errors: int
    incomplete: int
    mrr10: float
    hit1: float
    hit5: float
    hit10: float
    hit100: float
    half2000: float
    half8000: float
    full8000: float


class Summary(Record):
    summary: Aggregate
    by_language: dict[str, Aggregate]


def request(task: Task, cache: Path) -> Request:
    return Request(id=task.id, language=task.language, query=task.query, root=str(cache / 'corpus' / task.root))


def relative_path(name: str) -> str:
    path = Path(name)
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise ValueError(f'unsafe source path {name!r}')
    return str(path)


def source_lines(text: str) -> list[str]:
    """Normalize CRLF and avoid a phantom line after a final newline."""
    *lines, tail = text.replace('\r\n', '\n').split('\n')
    return [line + '\n' for line in lines] + ([tail] if tail else [])


def target_span(needle: Needle, text: str) -> tuple[int, int]:
    # Both release coordinate systems are zero-based and half-open.
    if needle.start_line is not None or needle.end_line is not None:
        start, end = needle.start_line, needle.end_line
        size = text.count('\n') + int(bool(text) and not text.endswith('\n'))
        if start is None or end is None or not 0 <= start < end <= size:
            raise ValueError('invalid target line range')
        return start + 1, end
    data = text.encode()
    start, end = needle.start_byte, needle.end_byte
    if start is None or end is None or not 0 <= start < end <= len(data):
        raise ValueError('invalid target byte range')
    data[start:end].decode()
    return data.count(b'\n', 0, start) + 1, data.count(b'\n', 0, end - 1) + 1


def parse_release(
    data: dict[str, list[Repository]], order: Sequence[str] | None = None
) -> tuple[dict[str, Files], list[Task]]:
    snapshots: dict[str, Files] = {}
    tasks: dict[str, Task] = {}
    for language, repos in data.items():
        for repo in repos:
            owner, name = repo.repo.rstrip('/').removesuffix('.git').split('/')[-2:]
            scope = relative_path(f'{language}-{owner}__{name}')
            if '/' in scope or scope in snapshots:
                raise ValueError(f'invalid or duplicate scope {scope}')
            files = repo.content
            for path in files:
                if path != relative_path(path):
                    raise ValueError(f'invalid source {path!r}')
            snapshots[scope] = files
            for index, needle in enumerate(repo.needles):
                ident = f'{scope}-{index:02d}'
                path = relative_path(needle.path)
                query = needle.description
                if not query.strip():
                    raise ValueError(f'empty description for {ident}')
                start, end = target_span(needle, files[path])
                tasks[ident] = Task(
                    id=ident, language=language, root=scope, query=query, path=path, start=start, end=end
                )
    if not tasks:
        raise ValueError('empty release')
    if order is None:
        order = list(tasks)
    if len(order) != len(tasks) or set(order) != tasks.keys():
        raise ValueError('order must contain each task ID exactly once')
    return snapshots, [tasks[ident] for ident in order]


def prepare(dataset: Path, cache: Path, order: Sequence[str] | None = None, pins: Pins | None = None) -> list[Task]:
    raw = dataset.read_bytes()
    content = gzip.decompress(raw) if raw.startswith(b'\x1f\x8b') else raw
    snapshots, tasks = parse_release(parse_json(dict[str, list[Repository]], content), order)
    hashes = {scope: json_sha256(files) for scope, files in snapshots.items()}
    if pins is not None:
        if hashes != pins.sources:
            raise ValueError('release differs from pinned source hashes')
        queries = {task.id: sha256(task.query) for task in tasks}
        for ident, expected in pins.queries.items():
            if queries.get(ident) != expected:
                raise ValueError(f'query differs from pin for {ident}')
    manifest = Manifest(
        dataset_sha256=sha256(raw),
        queries_sha256=json_sha256(tasks),
        repositories=[Snapshot(root=k, sha256=v) for k, v in hashes.items()],
    )
    if cache.exists() and any(cache.iterdir()):
        if read_json(Manifest, cache / 'manifest.json') != manifest:
            raise ValueError('cache was prepared for different data or task order')
        load_cache(cache)
        return tasks

    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache.parent) as tmp:
        staging = Path(tmp)
        for scope, files in snapshots.items():
            for path, text in files.items():
                dest = staging / 'corpus' / scope / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open('xb') as f:
                    f.write(text.encode())
        (staging / 'manifest.json').write_text(dumps(manifest), encoding='utf-8')
        (staging / 'queries.json').write_text(dumps(tasks), encoding='utf-8')
        staging.rename(cache)
    return tasks


def load_cache(cache: Path) -> tuple[list[Task], dict[str, Files]]:
    manifest = read_json(Manifest, cache / 'manifest.json')
    tasks = read_json(list[Task], cache / 'queries.json')
    if json_sha256(tasks) != manifest.queries_sha256:
        raise ValueError('cached tasks have changed')
    sources = {}
    corpus = cache / 'corpus'
    for repo in manifest.repositories:
        scope = relative_path(repo.root)
        root = corpus / scope
        if '/' in scope or corpus.is_symlink() or root.is_symlink():
            raise ValueError(f'invalid cached root {scope}')
        files = {}
        for entry in root.rglob('*'):
            if entry.is_symlink():
                raise ValueError(f'unexpected symlink {entry}')
            if entry.is_file():
                files[str(entry.relative_to(root))] = entry.read_bytes().decode()
        if json_sha256(files) != repo.sha256:
            raise ValueError(f'source snapshot changed for {scope}')
        sources[scope] = files
    return tasks, sources


def token_counter() -> TokenCounter:
    try:
        import tiktoken.load
    except ImportError as exc:
        raise RuntimeError('install tiktoken and cache o200k_base before scoring') from exc
    # The tokenizer normally fetches missing vocabulary files on first use.
    from unittest.mock import patch

    missing = RuntimeError('o200k_base missing from local tokenizer cache')
    with patch.object(tiktoken.load, 'read_file', side_effect=missing):
        encoding = tiktoken.get_encoding('o200k_base')

    @lru_cache(maxsize=32768)
    def count(line: str) -> int:
        return len(encoding.encode_ordinary(line))

    return count


def passage_lines(passage: Passage, root: Path, files: Files, lines: dict[str, list[str]]) -> tuple[str, range]:
    """Check a passage against its source and return the file and lines that it shows."""
    path = Path(passage.path)
    name = relative_path(str(path.relative_to(root) if path.is_absolute() else path))
    if name not in files:
        raise ValueError(f'path outside snapshot {name!r}')
    if name not in lines:
        lines[name] = source_lines(files[name])
    start, end = passage.start, passage.end
    if not 1 <= start <= end <= len(lines[name]):
        raise ValueError(f'invalid passage bounds in {name}')
    actual = passage.content.replace('\r\n', '\n')
    expected = ''.join(lines[name][start - 1 : end])
    # A renderer may add or omit the terminator of the last returned line.
    alternate = expected[:-1] if expected.endswith('\n') else expected + '\n'
    if actual not in (expected, alternate):
        raise ValueError(f'passage differs from source at {name}:{start}-{end}')
    return name, range(start, end + 1)


def score_task(task: Task, root: Path, files: Files, prediction: Prediction, count_tokens: TokenCounter) -> Score:
    """Charge each source coordinate once, stopping each prefix at its first overflow."""
    status = prediction.status
    passages: list[object] = []
    if status != 'error':
        if prediction.results is None:
            raise ValueError(f'missing results for {task.id}')
        passages = prediction.results
    total = task.end - task.start + 1
    used = covered = 0
    hits: dict[str, Coverage] = {}
    lines: dict[str, list[str]] = {}
    ranks: dict[str, int] = {}
    seen: set[tuple[str, int]] = set()

    def record(budget: int) -> None:
        hits[str(budget)] = Coverage(
            tokens=used, coverage=covered / total, half=2 * covered >= total, full=covered == total
        )

    for passage in passages[:PASSAGES]:
        path, indices = passage_lines(decode(Passage, passage, 'passage'), root, files, lines)
        ranks.setdefault(path, len(ranks) + 1)
        for number in indices:
            if len(hits) == len(BUDGETS):
                break
            key = path, number
            if key in seen:
                continue
            seen.add(key)
            cost = count_tokens(lines[path][number - 1])
            while len(hits) < len(BUDGETS) and used + cost > BUDGETS[len(hits)]:
                record(BUDGETS[len(hits)])
            if len(hits) < len(BUDGETS):
                used += cost
                if path == task.path and task.start <= number <= task.end:
                    covered += 1
    for budget in BUDGETS[len(hits) :]:
        record(budget)
    return Score(
        dataset='repoqa',
        id=task.id,
        language=task.language,
        status=status,
        rank=ranks.get(task.path),
        hits=hits,
    )


def select(tasks: list[Task], ids: Sequence[str] | None = None, languages: Collection[str] | None = None) -> list[Task]:
    if ids is not None:
        if len(ids) != len(set(ids)) or set(ids) - {task.id for task in tasks}:
            raise ValueError('selection must contain distinct known task IDs')
        wanted = set(ids)
        tasks = [task for task in tasks if task.id in wanted]
    if languages is not None:
        if set(languages) - {task.language for task in tasks}:
            raise ValueError('unknown language in selection')
        tasks = [task for task in tasks if task.language in languages]
    if not tasks:
        raise ValueError('empty selection')
    return tasks


def score(
    cache: Path,
    predictions: Iterable[Prediction],
    count_tokens: TokenCounter,
    ids: Sequence[str] | None = None,
    languages: Collection[str] | None = None,
) -> list[Score]:
    tasks, snapshots = load_cache(cache)
    expected = {task.id for task in tasks}
    selected = {t.id: t for t in select(tasks, ids, languages)}
    received: dict[str, Score] = {}
    for row in predictions:
        ident = row.id
        if ident not in expected:
            raise ValueError(f'unknown or duplicate prediction {ident!r}')
        expected.remove(ident)
        if ident in selected:
            task = selected[ident]
            received[ident] = score_task(task, cache / 'corpus' / task.root, snapshots[task.root], row, count_tokens)
    for ident in expected.intersection(selected):
        task = selected[ident]
        missing = Prediction(id=ident, status='error')
        received[ident] = score_task(task, cache / 'corpus' / task.root, snapshots[task.root], missing, count_tokens)
    return [received[ident] for ident in selected]


def aggregate(rows: Sequence[Score]) -> Aggregate:
    n = len(rows)
    statuses = Counter(row.status for row in rows)
    ranks = [row.rank for row in rows if row.rank is not None]

    def hit(cutoff: int) -> float:
        return sum(rank <= cutoff for rank in ranks) / n

    def half(budget: str) -> float:
        return sum(row.hits[budget].half for row in rows) / n

    return Aggregate(
        n=n,
        statuses=dict(statuses),
        errors=statuses['error'],
        incomplete=statuses['incomplete'],
        mrr10=sum(1 / rank for rank in ranks if rank <= 10) / n,
        hit1=hit(1),
        hit5=hit(5),
        hit10=hit(10),
        hit100=hit(100),
        half2000=half('2000'),
        half8000=half('8000'),
        full8000=sum(row.hits['8000'].full for row in rows) / n,
    )


Errors = (ValueError, KeyError, TypeError, OSError, RuntimeError)
SETTINGS: dict[str, object] = {'help_option_names': ['-h', '--help']}
Ids = Annotated[Path | None, typer.Option('--ids', metavar='FILE', help='JSON array of task IDs to select')]
Languages = Annotated[
    list[str] | None, typer.Option('--language', metavar='NAME', help='select a language, repeatable')
]
app = group(__doc__)


def selection(ctx: typer.Context, ids: Path | None, languages: list[str] | None) -> list[str] | None:
    if ids is not None and languages is not None:
        ctx.fail('--ids and --language are mutually exclusive')
    return read_json(list[str], ids) if ids else None


@app.command('prepare', context_settings=SETTINGS)
def prepare_command(
    ctx: typer.Context,
    dataset: Path,
    cache: Path,
    order: Annotated[Path | None, typer.Option()] = None,
    pins: Annotated[Path | None, typer.Option()] = None,
    ids: Ids = None,
    language: Languages = None,
) -> None:
    cache = cache.resolve()
    try:
        selected = selection(ctx, ids, language)
        tasks = prepare(
            dataset,
            cache,
            read_json(list[str], order) if order else None,
            read_json(Pins, pins) if pins else None,
        )
        for task in select(tasks, selected, language):
            emit(request(task, cache))
    except Errors as error:
        fail(str(error), code=2)


@app.command('score', context_settings=SETTINGS)
def score_command(
    ctx: typer.Context,
    cache: Path,
    results: Annotated[Path | None, typer.Argument()] = None,
    ids: Ids = None,
    language: Languages = None,
) -> None:
    cache = cache.resolve()
    try:
        selected = selection(ctx, ids, language)
        # Standard input stays open for the caller.
        with (
            nullcontext(sys.stdin) if results is None or results == Path('-') else results.open(encoding='utf-8')
        ) as stream:
            predictions = (parse_json(Prediction, line) for line in stream if line.strip())
            rows = score(cache, predictions, token_counter(), selected, language)
        for row in rows:
            emit(row)
        languages = sorted({row.language for row in rows})
        groups = {lang: aggregate([row for row in rows if row.language == lang]) for lang in languages}
        emit(Summary(summary=aggregate(rows), by_language=groups), file=sys.stderr)
    except Errors as error:
        fail(str(error), code=2)


if __name__ == '__main__':
    app()
