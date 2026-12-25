import gzip
import json
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from benchmarks.common.data import dumps, read_json
from benchmarks.public import repoqa

BODY = 'fn test() {\n  \n\treturn 42  \n}\n'
FILES = {'src/a': '// π\n' + BODY + BODY, 'src/b': BODY, 'lead': 'prefix\n'}
TASK = repoqa.Task(id='task', language='rust', root='scope', query='find it', path='src/a', start=2, end=5)


def passage(path: str, start: int, end: int, content: str) -> repoqa.Passage:
    return repoqa.Passage(path=path, start=start, end=end, content=content)


FULL = passage('src/a', 2, 5, BODY)
LEAD = passage('lead', 1, 1, 'prefix')


def evaluate(*results: object, prefix: int = 1, status: repoqa.Status = 'complete') -> repoqa.Score:
    # A controlled cost per line makes both boundaries exact without a vocabulary.
    return repoqa.score_task(
        TASK,
        Path('/scope'),
        FILES,
        repoqa.Prediction(id=TASK.id, status=status, results=list(results)),
        lambda line: prefix if line == 'prefix\n' else 1,
    )


def test_line_cost_uses_source_whitespace_and_real_terminators() -> None:
    text = 'a\r\n\r\n\tb  '
    task = repoqa.Task(id='id', language='go', root='root', query='locate', path='f', start=1, end=3)
    result = passage('f', 1, 3, 'a\n\n\tb  \n')
    charged = []

    def count(line: str) -> int:
        charged.append(line)
        return len(line)

    row = repoqa.score_task(task, Path('root'), {'f': text}, repoqa.Prediction(id='id', results=[result]), count)
    assert charged == ['a\n', '\n', '\tb  ']
    assert row.hits['8000'].tokens == 7


def test_overlap_and_duplicate_files() -> None:
    partial = passage('./src/a', 2, 4, 'fn test() {\r\n  \r\n\treturn 42  ')
    ending = passage('/scope/src/a', 4, 5, '\treturn 42  \n}')
    row = evaluate(LEAD, LEAD, partial, ending, FULL)
    assert row.rank == 2
    assert row.hits['8000'].dump() == {'tokens': 5, 'coverage': 1.0, 'half': True, 'full': True}


def test_identical_text_elsewhere_and_missing_whitespace_line() -> None:
    wrong_file = passage('src/b', 1, 4, BODY)
    duplicate = passage('src/a', 6, 9, BODY)
    row = evaluate(wrong_file, duplicate)
    assert row.rank == 2
    assert row.hits['8000'].coverage == 0
    start = passage('src/a', 2, 2, 'fn test() {')
    end = passage('src/a', 4, 5, '\treturn 42  \n}')
    hit = evaluate(start, end).hits['8000']
    assert hit.dump() == {'tokens': 3, 'coverage': 0.75, 'half': True, 'full': False}


def test_exact_limits_half_and_first_line_that_does_not_fit() -> None:
    hits = evaluate(LEAD, FULL, prefix=1998).hits
    assert hits['2000'].dump() == {'tokens': 2000, 'coverage': 0.5, 'half': True, 'full': False}
    assert hits['8000'].dump() == {'tokens': 2002, 'coverage': 1, 'half': True, 'full': True}
    assert evaluate(LEAD, FULL, prefix=7996).hits['8000'].full
    assert evaluate(LEAD, FULL, prefix=7997).hits['8000'].coverage == 0.75
    overflow = evaluate(LEAD, FULL, prefix=8001)
    assert overflow.rank == 2
    assert overflow.hits['8000'].tokens == 0
    assert evaluate(*([LEAD] * 50 + [FULL])).rank is None


@pytest.mark.parametrize(
    'changes',
    [
        {'path': '../src/a'},
        {'path': '/elsewhere/src/a'},
        {'path': 'missing'},
        {'start': 0},
        {'end': 10},
        {'content': None},
        {'content': BODY.replace('\t', ' ')},
        {'content': BODY.rstrip('}\n')},
    ],
)
def test_reject_fabricated_or_unscoped_source_even_after_overflow(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        evaluate(LEAD, FULL.dump() | changes, prefix=8001)


def test_complete_searches_need_results() -> None:
    with pytest.raises(ValueError, match='missing results for task'):
        repoqa.score_task(TASK, Path('/scope'), FILES, repoqa.Prediction(id=TASK.id), len)


def test_aggregate_includes_errors_and_partial_searches() -> None:
    half = passage('src/a', 2, 3, 'fn test() {\n  ')
    rows = [evaluate(LEAD, FULL), evaluate(half, status='incomplete'), evaluate(FULL, status='error'), evaluate()]
    summary = repoqa.aggregate(rows)
    assert summary.n == 4
    assert summary.errors == 1
    assert summary.incomplete == 1
    assert summary.hit1 == 0.25
    assert summary.hit5 == 0.5
    assert summary.mrr10 == 0.375
    assert summary.half2000 == 0.5
    assert summary.full8000 == 0.25


ORDER = ['go-toy__example-00', 'rust-toy__example-00']
QUERY = '  Locate a value.\n'


@pytest.fixture
def cache(tmp_path: Path) -> Path:
    cache = tmp_path / 'cache'
    needle = {'path': 'src/a', 'start_line': 1, 'end_line': 5, 'description': QUERY}
    repo = {'repo': 'toy/example', 'content': FILES, 'needles': [needle]}
    (tmp_path / 'test.json.gz').write_bytes(gzip.compress(json.dumps({'rust': [repo], 'go': [repo]}).encode()))
    repoqa.prepare(tmp_path / 'test.json.gz', cache, ORDER)
    return cache


def dataset(cache: Path) -> Path:
    return cache.parent / 'test.json.gz'


def test_gzip_order_coordinates_and_label_isolation(cache: Path) -> None:
    tasks = repoqa.prepare(dataset(cache), cache, ORDER)
    task = tasks[0]
    assert (task.start, task.end) == (2, 5)
    assert task.query == QUERY
    assert [t.id for t in tasks] == ORDER
    assert tasks == repoqa.prepare(dataset(cache), cache, ORDER)
    request = repoqa.request(task, cache)
    assert set(request.dump()) == {'id', 'root', 'query', 'language'}
    root = Path(request.root)
    assert {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()} == set(FILES)
    start = len('// π\n'.encode())
    coords = repoqa.Needle(path='src/a', description=QUERY, start_byte=start, end_byte=start + len(BODY.encode()))
    assert repoqa.target_span(coords, FILES['src/a']) == (2, 5)


@pytest.mark.parametrize('stdin', [False, True])
def test_score_reads_a_file_or_stdin_without_closing_stdin(
    cache: Path, monkeypatch: pytest.MonkeyPatch, *, stdin: bool
) -> None:
    prediction = repoqa.Prediction(id=ORDER[1], results=[FULL])
    source = cache.parent / 'results.jsonl'
    source.write_text(dumps(prediction) + '\n')
    expected = [row.dump() for row in repoqa.score(cache, [prediction], len)]
    streams = []

    def counter() -> repoqa.TokenCounter:
        streams.append(sys.stdin)
        return len

    monkeypatch.setattr(repoqa, 'token_counter', counter)
    for args in (['-'], []) if stdin else ([str(source)],):
        result = CliRunner().invoke(repoqa.app, ['score', str(cache), *args], input=source.read_text() if stdin else '')
        assert result.exit_code == 0, result.stderr
        assert [json.loads(line) for line in result.stdout.splitlines()] == expected
        assert json.loads(result.stderr)['summary']['full8000'] == 0.5
    assert not any(stream.closed for stream in streams)


def test_cli_prepares_requests_and_rejects_conflicting_selections(cache: Path) -> None:
    runner = CliRunner()
    order = cache.parent / 'order.json'
    order.write_text(json.dumps(ORDER))
    args = ['prepare', str(dataset(cache)), str(cache), '--order', str(order)]
    assert runner.invoke(repoqa.app, ['prepare', str(dataset(cache)), str(cache)]).exit_code == 2
    prepared = runner.invoke(repoqa.app, [*args, '--language', 'rust', '--language', 'go'])
    assert prepared.exit_code == 0, prepared.stderr
    root = cache.resolve() / 'corpus'
    assert prepared.stdout.splitlines() == [
        json.dumps({'id': ident, 'language': ident.split('-')[0], 'query': QUERY, 'root': str(root / ident[:-3])})
        for ident in ORDER
    ]
    ids = cache.parent / 'ids.json'
    ids.write_text(json.dumps(ORDER[:1]))
    conflict = runner.invoke(repoqa.app, ['score', str(cache), '--ids', str(ids), '--language', 'go'])
    assert conflict.exit_code == 2
    failed = runner.invoke(repoqa.app, [*args, '--language', 'c'])
    assert failed.exit_code == 2
    assert 'error: unknown language in selection' in failed.stderr
    assert runner.invoke(repoqa.app, ['-h']).exit_code == 0


def test_selection_and_missing_results(cache: Path) -> None:
    good = repoqa.Prediction(id=ORDER[1], results=[FULL])
    rows = repoqa.score(cache, [good], len)
    assert [row.id for row in rows] == ORDER
    assert [row.status for row in rows] == ['error', 'complete']
    assert repoqa.aggregate(rows).full8000 == 0.5
    assert repoqa.score(cache, [good], len, ids=ORDER[1:]) == rows[1:]
    assert repoqa.score(cache, [good], len, languages=['go']) == rows[:1]
    unknown = repoqa.Prediction(id='other', results=[])
    for bad in ([good, good], [unknown]):
        with pytest.raises(ValueError):
            repoqa.score(cache, bad, len)
    tasks = repoqa.load_cache(cache)[0]
    selections: list[list[str]] = [[], ['other'], [ORDER[0]] * 2]
    for bad_ids in selections:
        with pytest.raises(ValueError):
            repoqa.select(tasks, ids=bad_ids)
    invalid = cache.parent / 'invalid.json'
    invalid.write_text('null')
    with pytest.raises(ValueError):
        read_json(list[str], invalid)


def test_changed_source_labels_pins_or_order_are_rejected(cache: Path) -> None:
    with pytest.raises(ValueError):
        repoqa.prepare(dataset(cache), cache, ORDER[::-1])
    with pytest.raises(ValueError):
        repoqa.prepare(dataset(cache), cache, ORDER, pins=repoqa.Pins(sources={}, queries={}))
    (cache / 'corpus' / 'go-toy__example' / 'lead').write_text('altered')
    with pytest.raises(ValueError, match='source snapshot'):
        repoqa.load_cache(cache)
    (cache / 'queries.json').write_text('[]')
    with pytest.raises(ValueError, match='tasks'):
        repoqa.load_cache(cache)
