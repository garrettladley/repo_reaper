import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from rich.text import Text
from typer.testing import CliRunner

import benchmarks.issues.__main__ as cli
from benchmarks.common.data import Record, dumps, parse_json, read_jsonl
from benchmarks.issues import agent, corpus, evaluate, runner
from benchmarks.issues.corpus import evaluation_tree, isolated_environment, task_dir
from benchmarks.issues.evaluate import Coverage, Evaluation, FileRetrieval, QueryResult, evaluate_direct, select
from benchmarks.issues.models import Labels, Prepared, Row, RunConfig, SampleMode, Task
from benchmarks.issues.queries import searches
from benchmarks.issues.report import summarize
from benchmarks.issues.runner import run
from benchmarks.issues.sampling import PER_REPO, cohort
from benchmarks.tests.support import changed, issue_row

type Search = Callable[..., bytes]


def make_task(name: str, issue: str = 'Need fix', base: str = '0' * 40) -> Task:
    return Task(id=name, repo='owner/name', base=base, dataset='verified', issue=issue)


def prepared(task: Task, relevant: Labels, files: int = 1) -> Prepared:
    queries, literals = searches(task.issue)
    return Prepared(
        queries=queries,
        literals=literals,
        relevant=relevant,
        rg=[],
        files=files,
        bytes=18,
        missing=[],
        candidates=0,
        candidate_hits=0,
    )


class Example(Record):
    query: str
    narrative: str
    results: list[object]


class SearchInput(Record):
    examples: list[Example]


def respond(retrieved: Callable[[str], list[str]], seen: list[list[str]]) -> Search:
    """Stand in for the CLI. Check that no label reaches it and record its queries."""

    def search(argv: list[str], **_kwargs: object) -> bytes:
        payload = Path(argv[argv.index('--eval-data') + 1]).read_text()
        examples = parse_json(SearchInput, payload).examples
        if 'gold.py' in payload or any(row.results != [] or row.narrative for row in examples):
            raise AssertionError('labels reached the search')
        queries = [row.query for row in examples]
        seen.append(queries)
        results = [{'query': query, 'retrieved_docs': retrieved(query)} for query in queries]
        return json.dumps({'file_retrieval': {'queries': results}}).encode()

    return search


@dataclass
class Setup:
    root: Path
    tasks: list[Task]
    old_binary: Path
    old_output: Path
    config: RunConfig

    def save(self, task: Task, data: Prepared) -> Path:
        dest = task_dir(self.root, task)
        (dest / 'tree').mkdir(parents=True)
        path = dest / f'{task.id}.json'
        path.write_text(dumps(data))
        return path


@pytest.fixture
def setup(tmp_path: Path) -> Setup:
    root = tmp_path
    tasks = [make_task(f'issue-{i}', f'Need fix {i}', str(i) * 40) for i in range(2)]
    old_binary, old_output = root / 'old', root / 'old.jsonl'
    config = RunConfig(
        cache=root,
        output=root / 'new.jsonl',
        binary=root / 'new',
        reference=(old_binary, old_output),
        split='dev',
        timeout=10,
        algo='code',
        context_lines=210,
        transient=True,
    )
    config.binary.write_bytes(b'new')
    old_binary.write_bytes(b'old')
    return Setup(root, tasks, old_binary, old_output, config)


@pytest.mark.parametrize('n', [1, PER_REPO - 1, PER_REPO, PER_REPO + 1, 100])
def test_complement_preserves_the_original_sample(n: int) -> None:
    tasks = [make_task(f'id{i}') for i in range(n)]
    primary = cohort(tasks, 'balanced')
    additional = cohort(reversed(tasks), 'remaining')
    assert len(primary) == min(PER_REPO, n)
    assert not {task.id for task in primary} & {task.id for task in additional}
    assert primary + additional == cohort(tasks, 'all')
    assert sorted(t.id for t in primary + additional) == sorted(t.id for t in tasks)


@pytest.mark.parametrize('sample', ['balanced', 'remaining', 'all'])
def test_duplicate_ids_are_rejected(sample: SampleMode) -> None:
    with pytest.raises(ValueError):
        cohort([make_task('id'), make_task('id')], sample)


def test_existing_corpus_survives_exception(setup: Setup) -> None:
    task = setup.tasks[0]
    data = setup.save(task, prepared(task, {}))
    with pytest.raises(RuntimeError), evaluation_tree(setup.root, task, True) as path:
        assert path == data.parent
        raise RuntimeError('stop')
    assert data.exists()


def test_corpus_boundary_is_empty_and_outside_the_search_tree(tmp_path: Path) -> None:
    (tmp_path / 'tree').mkdir()
    env = isolated_environment(tmp_path)
    assert env['HOME'] == env['XDG_CONFIG_HOME']
    marker = tmp_path / '.git'
    assert Path(env['HOME']) == marker
    assert not list((tmp_path / 'tree').iterdir())
    assert isolated_environment(tmp_path) == env
    (marker / 'config').write_text('preserve')
    with pytest.raises(ValueError):
        isolated_environment(tmp_path)
    assert (marker / 'config').read_text() == 'preserve'


COVERAGE: dict[str, object] = {'indexed_documents': 2, 'skipped_documents': 0, 'respect_gitignore': False}


@pytest.fixture
def incomplete(setup: Setup, monkeypatch: pytest.MonkeyPatch) -> Callable[[dict[str, object]], Row]:
    task = make_task('test', 'term')
    dest = setup.save(task, prepared(task, {}, files=2)).parent
    config = RunConfig(setup.root, Path('rr'), setup.root / 'out', 'dev', timeout=5)
    report = Evaluation(
        file_retrieval=FileRetrieval(
            queries=[QueryResult(query=query, retrieved_docs=['a']) for query in searches('term')[0].values()]
        )
    )

    def check(extra: dict[str, object]) -> Row:
        calls: list[tuple[list[str], dict[str, str]]] = []

        def search(argv: list[str], *, env: dict[str, str], **_kwargs: object) -> bytes:
            calls.append((argv, env))
            return dumps(report.dump() | extra).encode()

        monkeypatch.setattr(evaluate.subprocess, 'check_output', search)
        row = evaluate_direct(config, task, dest)
        ((argv, env),) = calls
        assert argv[argv.index('--respect-gitignore') + 1] == 'false'
        assert Path(env['HOME']) == dest / '.git'
        return row

    return check


def test_complete_walk_is_checked(incomplete: Callable[[dict[str, object]], Row]) -> None:
    assert incomplete({'corpus': COVERAGE}).checked_count is True
    assert not incomplete({}).has('checked_count')
    assert Coverage.model_validate(COVERAGE).indexed_documents == 2


@pytest.mark.parametrize('bad', [{'indexed_documents': 1}, {'skipped_documents': 1}, {'respect_gitignore': True}])
def test_reject_incomplete_walk_even_if_ranking_looks_plausible(
    incomplete: Callable[[dict[str, object]], Row], bad: dict[str, object]
) -> None:
    with pytest.raises(ValueError, match='coverage'):
        incomplete({'corpus': COVERAGE | bad})


def test_paired_runs_reuse_one_tree_and_resume_partial_pairs(
    setup: Setup, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[tuple[str, Path]] = []

    def prepare(_cache: Path, task: Task, dest: Path) -> None:
        dest.mkdir()
        (dest / 'id').write_text(task.id)

    def evaluate_stub(job: RunConfig, task: Task, dest: Path, probes: object) -> Row:
        assert probes is None
        assert not job.formats
        assert (dest / 'id').read_text() == task.id
        expected = ('code', None, 210) if job.binary.name == 'new' else (None, None, None)
        assert (job.algo, job.lines, job.context_lines) == expected
        seen.append((job.binary.name, dest))
        return changed(
            issue_row({}),
            id=task.id,
            base=task.base,
            split=job.split,
            algo=job.algo,
            query_hash=select(job, task).fingerprint,
            lines=job.lines,
            context_lines=job.context_lines,
            corpus_policy='isolated-text-v1',
        )

    monkeypatch.setattr(corpus, 'prepare', prepare)
    monkeypatch.setattr(runner, 'evaluate_direct', evaluate_stub)
    resumed = replace(setup.config, resume=True)
    run(setup.config, setup.tasks)
    assert [b for b, _ in seen] == ['new', 'old', 'old', 'new']
    assert seen[0][1] == seen[1][1]
    assert seen[2][1] == seen[3][1]
    assert all(not path.exists() for _, path in seen)
    log = capsys.readouterr()
    assert log.out == ''
    assert [line.split()[:2] for line in log.err.splitlines()] == [
        ['issue-0', 'new.jsonl'],
        ['issue-0', 'old.jsonl'],
        ['issue-1', 'old.jsonl'],
        ['issue-1', 'new.jsonl'],
    ]
    ref = setup.old_output
    ref.write_text(ref.read_text().splitlines()[0] + '\n')
    seen.clear()
    run(resumed, setup.tasks)
    assert [b for b, _ in seen] == ['old']
    assert [row.id for row in read_jsonl(Row, ref)] == [t.id for t in setup.tasks]
    saved = ref.read_text()
    legacy = [row.dump() for row in read_jsonl(Row, ref)]
    for record in legacy:
        del record['corpus_policy']
    ref.write_text(''.join(json.dumps(row) + '\n' for row in legacy))
    with pytest.raises(ValueError, match='corpus policy'):
        run(resumed, setup.tasks)
    ref.write_text(saved)
    setup.config.binary.write_bytes(b'different')
    with pytest.raises(ValueError):
        run(resumed, setup.tasks)


def test_formats_share_labels_and_do_not_resume_a_plain_run(setup: Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    config = replace(setup.config, formats=True, context_lines=None, transient=False)
    issue = 'Broken `buildFile`\r\n\n  Deuxième ligne.'
    task = make_task('issue-0', issue)
    data = prepared(task, {'gold.py': []})
    saved = setup.save(task, data)
    original = data.queries
    queries, same = searches(issue, formats=True)
    assert same == data.literals
    assert {k: queries[k] for k in original} == original
    assert queries['collapsed'] == 'Broken `buildFile` Deuxième ligne.'
    for style in ('markdown', 'request', 'subject', 'tagged'):
        assert issue in queries[style]
    seen: list[list[str]] = []
    monkeypatch.setattr(evaluate.subprocess, 'check_output', respond(lambda _: [], seen))
    run(config, [task])
    assert seen == [list(queries.values())] * 2
    run(replace(config, resume=True), [task])
    assert len(seen) == 2
    with pytest.raises(ValueError, match='different benchmark'):
        run(replace(config, resume=True, formats=False), [task])
    assert parse_json(Prepared, saved.read_text()) == data
    (row,) = read_jsonl(Row, config.output)
    assert row.relevant == data.relevant
    assert set(row.ranked) == {*queries, 'rg'}


def test_direct_queries_hide_issue_and_fix_and_share_one_selector(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = replace(setup.config, probes='suggested', context_lines=None, transient=False)
    for task in setup.tasks:
        setup.save(task, prepared(task, {'gold.py': []}))
    calls: list[list[str]] = []
    greps: list[list[str]] = []
    suggestions = iter([['class User', 'register'], []])
    binaries: list[Path] = []

    def ripgrep(_root: Path, literals: list[str]) -> list[str]:
        greps.append(literals)
        return ['gold.py']

    def suggest(binary: Path, _issue: str, _timeout: float) -> list[str]:
        binaries.append(binary)
        return next(suggestions)

    monkeypatch.setattr(evaluate, 'ripgrep', ripgrep)
    monkeypatch.setattr(agent, 'suggest', suggest)
    monkeypatch.setattr(evaluate.subprocess, 'check_output', respond(lambda query: ['gold.py'] if query else [], calls))
    run(config, setup.tasks)
    assert binaries == [config.binary] * 2
    assert len(greps) == 1
    assert calls == [['class User', 'class User register']] * 2 + [['', '']] * 2
    rows = {row.id: row for row in read_jsonl(Row, config.output)}
    stats = summarize(rows)
    assert stats.tasks_with_probes == 1
    assert stats.queries['first_probe']['recall'] == 0.5
    assert stats.given_probes is not None
    assert stats.given_probes['literals']['recall'] == 1.0
    rows['issue-1'].ranked['literals'].append('gold.py')
    with pytest.raises(ValueError, match='inconsistent direct'):
        summarize(rows)


def test_invalid_outputs_fail_before_writing(setup: Setup) -> None:
    setup.old_output.write_text('preserve')
    with pytest.raises(FileExistsError):
        run(setup.config, setup.tasks)
    assert not setup.config.output.exists()
    with pytest.raises(ValueError):
        run(replace(setup.config, reference=(setup.old_binary, setup.config.output)), setup.tasks)
    assert not setup.config.output.exists()


def test_replace_validates_the_budget_again(setup: Setup) -> None:
    with pytest.raises(ValueError, match='not both'):
        replace(setup.config, lines=5)


@pytest.mark.parametrize(
    ('argv', 'message'),
    [
        (['run', '--split', 'dev'], '--output is required'),
        (['agent', '--split', 'dev', '--output', 'x', '--lines', '1', '--context-lines', '1'], 'exclusive'),
        (['list', '--split', 'dev', '--transport', 'paths'], '--transport paths requires agent'),
        (['fetch', '--split', 'dev', '--probes', 'suggested'], '--probes suggested requires run or agent'),
        (['run', '--split', 'dev', '--suite', 'qa', '--output', 'x', '--lines', '3'], 'Q&A provides'),
        (['list', '--split', 'other'], 'other'),
    ],
)
def test_cli_rejects_incompatible_options(tmp_path: Path, argv: list[str], message: str) -> None:
    result = CliRunner().invoke(cli.app, [*argv, '--cache', str(tmp_path / 'cache')])
    assert result.exit_code == 2
    assert message in Text.from_ansi(result.stderr).plain
    assert not (tmp_path / 'cache').exists()


def test_cli_lists_tasks_and_defaults_the_agent_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert CliRunner().invoke(cli.app, ['--help']).exit_code == 0
    tasks = [make_task('a'), make_task('b', base='1' * 40)]
    monkeypatch.setattr(cli, 'cases', lambda *_args: iter(tasks))
    monkeypatch.setattr(cli, 'split', lambda _repo: 'dev')
    result = CliRunner().invoke(cli.app, ['list', '--split', 'dev', '--cache', str(tmp_path)])
    assert result.exit_code == 0
    assert result.stdout == ''.join(f'verified owner/name {t.id} {t.base}\n' for t in tasks)
    empty = CliRunner().invoke(cli.app, ['list', '--split', 'test', '--cache', str(tmp_path)])
    assert empty.exit_code == 2
    assert 'no tasks selected' in empty.stderr
    configs: list[RunConfig] = []
    monkeypatch.setattr(cli, 'run', lambda config, _selected: configs.append(config))
    argv = ['agent', '--split', 'dev', '--cache', str(tmp_path), '--output', str(tmp_path / 'out')]
    assert CliRunner().invoke(cli.app, argv).exit_code == 0
    assert CliRunner().invoke(cli.app, [*argv, '--context-lines', '9']).exit_code == 0
    assert [(c.lines, c.context_lines, c.action) for c in configs] == [(21, None, 'agent'), (None, 9, 'agent')]


def test_cli_reports_failed_fetches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(_cache: Path, repo: str, _tasks: object) -> None:
        raise cli.subprocess.CalledProcessError(128, ['git', 'fetch', repo])

    monkeypatch.setattr(cli, 'cases', lambda *_args: iter([make_task('a')]))
    monkeypatch.setattr(cli, 'split', lambda _repo: 'dev')
    monkeypatch.setattr(cli, 'fetch_bases', refuse)
    result = CliRunner().invoke(cli.app, ['fetch', '--split', 'dev', '--cache', str(tmp_path)])
    assert result.exit_code == 1
    assert "failed to fetch ['owner/name']" in result.stderr
