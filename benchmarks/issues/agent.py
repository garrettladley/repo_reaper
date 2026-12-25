"""Rank actual ripgrep output for a sequence of fixed strings under a fixed context budget."""

import subprocess
import tempfile
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Annotated, Literal

from pydantic import Field, TypeAdapter, ValidationError

from benchmarks.common.data import Record, decode, explain, parse_json
from benchmarks.common.process import check_search
from benchmarks.issues.models import Labels, RunConfig, Span
from benchmarks.issues.passages import Budget, budget_args, fixed_window, line_count, validate
from benchmarks.issues.queries import by_count

CONTEXT = 3
RG = ['rg', '--no-config', '--encoding', 'none', '--threads=2', '--no-ignore', '--hidden', '--fixed-strings']


class Excerpt(Span):
    content: str


class Hit(Record):
    """One reranked file. An excerpt adds its span and content."""

    path: str


class PathText(Record):
    text: str


class MatchData(Record):
    path: PathText
    submatches: list[object]


class Match(Record):
    type: Literal['match']
    data: MatchData


class Other(Record):
    """A begin, end, context or summary event, which does not count matches."""

    type: Literal['begin', 'end', 'context', 'summary']


EVENT: TypeAdapter[Match | Other] = TypeAdapter(Annotated[Match | Other, Field(discriminator='type')])


def parse_event(line: bytes) -> Match | Other:
    try:
        return EVENT.validate_json(line, strict=True)
    except ValidationError as error:
        raise explain(error, 'rg event') from None


class Session(Record):
    """Rankings, their excerpts and the cost of one replayed session."""

    ranked: dict[str, list[str]]
    candidates: int
    candidate_hits: int
    seconds: float
    rg_seconds: float
    rerank_seconds: float
    candidate_counts: list[int]
    input_bytes: int
    json_bytes: int
    count_rg_seconds: float
    spans: dict[str, list[Span | None]]


def suggest(binary: Path, issue: str, timeout: float) -> list[str]:
    """Ask the CLI for literals using only the raw issue."""
    result = subprocess.run(
        [str(binary), '--suggest', '--json', '-n3', '--', issue], stdout=subprocess.PIPE, timeout=timeout, check=False
    )
    found = check_search(result, 'suggestion')
    words = parse_json(list[str], result.stdout)
    if (
        len(words) > 3
        or len(set(words)) != len(words)
        or bool(words) != found
        or any(not word or len(word) > 64 or any(c in word for c in '\x00\r\n') for word in words)
    ):
        raise ValueError('invalid suggested search strings')
    return words


def replay(
    root: Path, literals: Sequence[str], stream: IO[bytes], timeout: float
) -> tuple[list[str], list[int], float]:
    """Execute one independent fixed-string command per literal without shell interpolation."""
    counts: Counter[str] = Counter()
    steps = []
    seconds = 0.0
    for word in literals:
        command = [*RG, '--json', '-C', str(CONTEXT), '-e', word, '.']
        start = time.perf_counter()
        result = subprocess.run(command, cwd=root, stdout=stream, stderr=subprocess.PIPE, timeout=timeout, check=False)
        seconds += time.perf_counter() - start
        check_search(result, 'rg')
        steps.append(stream.tell())

    stream.seek(0)
    cumulative = []
    for end in steps:
        while stream.tell() < end:
            event = parse_event(stream.readline())
            if isinstance(event, Match):
                counts[event.data.path.text.removeprefix('./')] += len(event.data.submatches)
        cumulative.append(len(counts))
    # Force an OS-level rewind too, even when the entire stream fits in the read buffer.
    stream.seek(0, 2)
    stream.seek(0)
    return by_count(counts), cumulative, seconds


def path_stream(root: Path, literals: Sequence[str], stream: IO[bytes], timeout: float) -> tuple[set[str], float]:
    """Search once with the union of all fixed strings. No arguments are shell-parsed."""
    if not literals:
        return set(), 0.0
    flags = [arg for word in literals for arg in ('-e', word)]
    start = time.perf_counter()
    result = subprocess.run(
        [*RG, '-l', '-0', *flags, '.'], cwd=root, stdout=stream, stderr=subprocess.PIPE, timeout=timeout, check=False
    )
    elapsed = time.perf_counter() - start
    found = check_search(result, 'rg')
    stream.seek(0)
    names = stream.read().split(b'\0')
    if names.pop() or b'' in names or bool(names) != found:
        raise ValueError('incorrectly framed paths or status from rg')
    stream.seek(0)
    return {name.decode().removeprefix('./') for name in names}, elapsed


def check_excerpts(root: Path, rows: list[Hit], budget: Budget) -> list[Span | None]:
    """Check each excerpt against its source file and the remaining line budget."""
    spans: list[Span | None] = []
    for row in rows:
        width = budget.limit()
        fields = row.dump()
        if not width:
            if fields.keys() - {'path', 'score'}:
                raise ValueError('unexpected excerpt with no line budget')
            budget.consume(0)
            spans.append(None)
            continue
        hit = decode(Excerpt, fields, 'excerpt')
        text = (root / row.path).read_bytes()
        validate(text, hit, width)
        budget.consume(line_count(hit))
        if text[hit.start_byte : hit.end_byte].decode() != hit.content:
            raise ValueError('reranker returned incorrect content')
        spans.append(Span(start=hit.start, end=hit.end, start_byte=hit.start_byte, end_byte=hit.end_byte))
    return spans


def count_excerpts(root: Path, paths: Sequence[str], literals: Sequence[str], budget: Budget) -> list[Span | None]:
    """A raw fixed-string search starts with a single match plus its context."""
    spans = []
    for path in paths:
        span = fixed_window((root / path).read_bytes(), min(budget.limit(), 2 * CONTEXT + 1), literals)
        budget.consume(line_count(span))
        spans.append(span)
    return spans


def evaluate(job: RunConfig, root: Path, issue: str, literals: Sequence[str], relevant: Labels) -> Session:
    """Search, rerank and check one session. Labels only count recovered candidates."""
    with tempfile.TemporaryFile(dir=job.cache) as stream:
        # The separate JSON run supplies the independent count baseline and
        # checks that batching -e flags yields exactly the same file set.
        candidates, cumulative, count_seconds = replay(root, literals, stream, job.timeout)
        json_bytes = stream.seek(0, 2)
        stream.seek(0)
        rg_seconds = count_seconds
        flag = '--stdin'
        if job.transport == 'paths':
            stream.truncate(0)
            names, rg_seconds = path_stream(root, literals, stream, job.timeout)
            if names != set(candidates):
                raise ValueError('different candidate sets for JSON and path probes')
            flag = '--paths0'
        input_bytes = stream.seek(0, 2)
        stream.seek(0)
        command = [
            str(job.binary.resolve()),
            flag,
            '--json',
            *budget_args(job.lines, job.context_lines),
            '--top-n',
            '10',
            *(['--ranking-algorithm', job.algo] if job.algo is not None else []),
            '--',
            issue,
        ]
        start = time.perf_counter()
        result = subprocess.run(
            command, cwd=root, stdin=stream, stdout=subprocess.PIPE, timeout=job.timeout, check=False
        )
        rerank_seconds = time.perf_counter() - start
    found = check_search(result, 'pipeline')
    hits = parse_json(list[Hit], result.stdout, 'pipeline')
    if bool(hits) != found:
        raise ValueError('inconsistent pipeline status')
    paths = [hit.path for hit in hits]
    if len(paths) > 10 or len(paths) != len(set(paths)) or not set(paths).issubset(candidates):
        raise ValueError('reranking introduced duplicate, extra or unknown candidates')
    top = candidates[:10]
    return Session(
        ranked={'agent': paths, 'count': top},
        spans={
            'agent': check_excerpts(root, hits, Budget(len(hits), job.lines, job.context_lines)),
            'count': count_excerpts(root, top, literals, Budget(len(top), job.lines, job.context_lines)),
        },
        candidates=len(candidates),
        candidate_hits=len(set(candidates) & relevant.keys()),
        seconds=rg_seconds + rerank_seconds,
        rg_seconds=rg_seconds,
        rerank_seconds=rerank_seconds,
        candidate_counts=cumulative,
        input_bytes=input_bytes,
        json_bytes=json_bytes,
        count_rg_seconds=count_seconds,
    )
