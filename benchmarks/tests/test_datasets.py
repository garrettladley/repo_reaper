import json
from collections.abc import Iterable
from pathlib import Path

import pytest

from benchmarks.issues import evaluate, sampling
from benchmarks.issues.corpus import prepare, task_dir
from benchmarks.issues.datasets import FILES, extra_task, parquet
from benchmarks.issues.evaluate import evaluate_direct
from benchmarks.issues.models import RunConfig, SampleMode, Task
from benchmarks.issues.runs import validate
from benchmarks.issues.sampling import LIVE_PROJECTS, panel, questions, references
from benchmarks.tests.support import changed

PATCH = 'diff --git a/x.cs b/x.cs\n--- a/x.cs\n+++ b/x.cs\n@@ -1 +1 @@\n-old\n+new\n'
INSERT = 'diff --git a/y b/y\n--- /dev/null\n+++ b/y\n@@ -0,0 +1 @@\n+new\n'


def issue(name: str, repo: str = 'org/repo', source: str = 'pro', change: str = PATCH) -> Task:
    result = extra_task(source, repo, name, '1' * 40, 'repair the queue', 'C#')
    result.patch = change
    return result


def question(name: str, answer: str) -> Task:
    result = extra_task('atlas', 'a/b', name, 'a' * 40, 'How is the queue drained?', 'Go')
    result.answer = answer
    return result


def test_hashes_cover_every_source_and_reject_corruption(tmp_path: Path) -> None:
    lines = (Path(__file__).parents[1] / 'issues' / 'datasets.sha256').read_text().splitlines()
    assert sorted(x.split()[1] for x in lines) == sorted(k + '.parquet' for k in FILES)
    (tmp_path / 'atlas.parquet').write_bytes(b'unexpected')
    with pytest.raises(ValueError, match='hash'):
        parquet(tmp_path, 'atlas', False)


def test_only_localizable_tasks_and_exclusive_projects() -> None:
    sources = [
        ('pro', [issue('a', 'org/Repo'), issue('b', 'org/original'), issue('c', 'org/new', change=INSERT)]),
        ('live-cs', [issue('d', 'org/repo', 'live-cs'), issue('e', 'org/other', 'live-cs')]),
    ]
    rows = list(panel(sources, {'org/original'}, 'balanced'))
    assert [r.id for r in rows] == ['pro-a', 'live-cs-e']
    assert [r.repo for r in rows] == ['org/repo', 'org/other']


def test_input_order_and_task_count_do_not_change_project_weights() -> None:
    rows = [issue(str(i), f'org/r{i % 10}', 'live-cs') for i in range(40)]

    def select(items: Iterable[Task], sample: SampleMode) -> list[str]:
        return [r.id for r in panel([('live-cs', items)], set(), sample)]

    first = select(rows, 'balanced')
    rest = select(rows, 'remaining')
    assert first == select(reversed(rows), 'balanced')
    assert len(first) == 2 * LIVE_PROJECTS
    assert not set(first).intersection(rest)
    assert sorted(first + rest) == sorted(select(rows, 'all'))
    with pytest.raises(ValueError):
        list(panel([('pro', [issue('a'), issue('a')])], set(), 'all'))


@pytest.mark.parametrize(
    ('repo', 'ident', 'base'),
    [('org/..', 'id', '1' * 40), ('/repo', 'id', '1' * 40), ('owner/repo', '../id', '1' * 40), ('o/r', 'id', 'HEAD')],
)
def test_reject_unsafe_names_and_revision_expressions(repo: str, ident: str, base: str) -> None:
    with pytest.raises(ValueError, match='invalid task metadata'):
        extra_task('pro', repo, ident, base, 'question', 'go')


def test_unprompted_exact_paths_only() -> None:
    files = {'pkg/queue.go', 'src/body.rs', 'lib/state.py', 'README.md', 'src/lib/state.py'}
    answer = (
        'Trace ./pkg/queue.go:4, src/body.rs, src/body.rs and src/lib/state.py. '
        'See README.md or missing/topic.go. Do not credit archive/lib/state.py.'
    )
    assert references('How does Queue.go call the handler?', answer, files) == {
        'src/body.rs': [],
        'src/lib/state.py': [],
    }
    assert not references('', 'archives/src/body.rs src/body.rs.bak', files)


def test_unscorable_questions_are_counted_and_answers_do_not_reach_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [
        question(str(i), answer) for i, answer in enumerate(('See lib/worker.go in the scheduler.', 'No file named.'))
    ]
    listings: list[object] = []

    def ls_tree(args: object, **_kwargs: object) -> bytes:
        listings.append(args)
        return b'lib/worker.go\0'

    monkeypatch.setattr(sampling.subprocess, 'check_output', ls_tree)
    selected = questions(rows, lambda _: Path('/unused'))
    assert len(listings) == 1
    assert '1/2' in capsys.readouterr().err
    (row,) = selected
    assert row.answer is None

    def search(args: list[str], **_kwargs: object) -> bytes:
        raw = Path(args[args.index('--eval-data') + 1]).read_text()
        assert 'worker.go' not in raw
        assert 'scheduler' not in raw
        queries = [{'query': e['query'], 'retrieved_docs': []} for e in json.loads(raw)['examples']]
        return json.dumps({'file_retrieval': {'queries': queries}}).encode()

    dest = task_dir(tmp_path, row)
    (dest / 'tree/lib').mkdir(parents=True)
    (dest / 'tree/lib/worker.go').write_text('queue\n')
    (dest / 'size.json').write_text('{"files": 1, "bytes": 6}')
    prepare(tmp_path, row)
    assert capsys.readouterr().out == f'{row.id} 1 6 excluded targets: []\n'
    monkeypatch.setattr(evaluate.subprocess, 'check_output', search)
    result = evaluate_direct(RunConfig(tmp_path, Path('rr'), tmp_path / 'out', 'dev'), row, dest)
    assert result.relevant == {'lib/worker.go': []}
    assert result.language == 'go'
    with pytest.raises(ValueError):
        validate({'a': result, 'b': changed(result, dataset='pro')})
