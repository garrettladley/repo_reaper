"""Load pinned issues and repository questions.

Read benchmark records and Git blobs as data. No build, solution, verifier,
repository hook or environment setup from a benchmark is executed.
"""

import itertools
import re
import subprocess
import tempfile
from collections.abc import Iterator
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import TYPE_CHECKING, assert_never

from benchmarks.common.data import checksums, decode, file_sha256
from benchmarks.issues.models import SampleMode, Suite, Task
from benchmarks.issues.sampling import cohort, panel

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection

LIVE = ('SWE-bench-Live/MultiLang', 'dd79647e74fd1db6297b636edbed3a528bf0ef05')
LANGUAGES = ('c', 'cpp', 'cs', 'go', 'java', 'js', 'rust', 'ts')
KOTLIN = '5558009c15c1b2c316104f04258f18b7df4753a3'
# Dataset, revision and shard of each Parquet file. Hashes are in datasets.sha256.
FILES = {
    'verified': ('princeton-nlp/SWE-bench_Verified', 'c104f840cc67f8b6eec6f759ebc8b2693d585d4a', 'test'),
    'multi': ('SWE-bench/SWE-bench_Multilingual', '846e647b9f33c0b51b739d005d13d85493c9af09', 'test'),
    'pro': ('ScaleAI/SWE-bench_Pro', '2d52cb3df914a3fcf80c7f66738b3a88ae37fc50', 'default/test'),
    'atlas': ('ArtificialAnalysis/SWE-Atlas-QnA-AA', '1f28d51b6e191e9f2bfdc22b09d92eecdab6654e', 'test'),
    **{'live-' + lang: (*LIVE, lang) for lang in LANGUAGES},
}


def parquet(cache: Path, name: str, fetch: bool) -> str:
    """Return a verified local file, downloading it first if requested."""
    repo, revision, shard = FILES[name]
    path = cache / (name + '.parquet')
    expected = checksums(Path(__file__).with_suffix('.sha256').read_text().splitlines())[path.name]
    if fetch and not path.exists():
        url = f'https://huggingface.co/datasets/{repo}/resolve/{revision}/data/{shard}-00000-of-00001.parquet'
        with tempfile.TemporaryDirectory(dir=cache) as work:
            download = Path(work) / path.name
            subprocess.run(['curl', '-fsSL', '--retry', '3', url, '-o', download], check=True)
            if file_sha256(download) != expected:
                raise ValueError(f'unexpected dataset hash for {name}')
            download.rename(path)
        return str(path)
    if file_sha256(path) != expected:
        raise ValueError(f'unexpected dataset hash for {name}')
    return str(path)


def query[T](db: DuckDBPyConnection, kind: type[T], sql: str, *args: str) -> T:
    return decode(kind, db.execute(sql, args).fetchall())


def task(dataset: str, repo: str, ident: str, base: str, issue: str) -> Task:
    if (
        not re.fullmatch(r'[\w.-]+/[\w.-]+', repo, flags=re.ASCII)
        or any(part in ('.', '..') for part in repo.split('/'))
        or not re.fullmatch('[a-zA-Z0-9_.-]+', ident)
        or not re.fullmatch('[0-9a-f]{40}', base)
        or not issue.strip()
        or '\0' in issue
    ):
        raise ValueError(f'invalid task metadata for {ident!r}')
    return Task(dataset=dataset, repo=repo, id=ident, base=base, issue=issue)


def extra_task(dataset: str, repo: str, ident: str, base: str, issue: str, language: str) -> Task:
    """Additional sources fold repository names and qualify their IDs to avoid collisions."""
    result = task(dataset, repo.lower(), f'{dataset}-{ident}', base, issue)
    result.language = language.lower()
    return result


def swe(db: DuckDBPyConnection, cache: Path, fetch: bool, sample: SampleMode) -> Iterator[Task]:
    for name in ('verified', 'multi'):
        rows = query(
            db,
            list[tuple[str, str, str, str, str]],
            'SELECT repo, instance_id, base_commit, problem_statement, patch '
            'FROM read_parquet(?) ORDER BY repo, instance_id',
            parquet(cache, name, fetch),
        )
        for _, group in itertools.groupby(rows, key=lambda row: row[0]):
            tasks = []
            for repo, ident, base, issue, patch in group:
                tasks.append(task(name, repo, ident, base, issue))
                tasks[-1].patch = patch
            yield from cohort(tasks, sample)


def kotlin(cache: Path, fetch: bool) -> Iterator[Task]:
    path = cache / 'kotlin.git'
    git = ['git', '-C', str(path)]
    if fetch and not path.exists():
        subprocess.run(['git', 'init', '--bare', '-q', path], check=True)
    if fetch and subprocess.run([*git, 'cat-file', '-e', KOTLIN], stderr=subprocess.DEVNULL, check=False).returncode:
        # The environment images and large archives are unnecessary.
        subprocess.run(
            [
                *git,
                '-c',
                'fetch.fsckObjects=true',
                '-c',
                'pack.threads=1',
                'fetch',
                '-q',
                '--no-tags',
                '--depth=1',
                '--filter=blob:limit=262144',
                'https://github.com/Kotlin/kotlin-swe-bench.git',
                KOTLIN + ':refs/tasks/collection',
            ],
            check=True,
        )
    root = 'tasks/benchmark_2.0'
    entries = subprocess.check_output([*git, 'ls-tree', '--name-only', f'{KOTLIN}:{root}'], text=True).splitlines()
    if len(entries) != 71:
        raise ValueError('incomplete Kotlin benchmark')

    def read(entry: str, name: str) -> str:
        return subprocess.check_output([*git, 'cat-file', 'blob', f'{KOTLIN}:{root}/{entry}/{name}']).decode()

    for entry in entries:
        # Parse only the literal provenance fields from the pinned release.
        (repo,) = re.findall(r'^repository_url = "https://github.com/([^"]+)"$', read(entry, 'task.toml'), re.MULTILINE)
        (base,) = re.findall(
            r'^git checkout ([a-f0-9]{40})$', read(entry, 'environment/debug/prepare.sh'), re.MULTILINE
        )
        result = extra_task('kotlin', repo, entry, base, read(entry, 'instruction.md'), 'kotlin')
        result.patch = read(entry, 'solution/fix.patch')
        yield result


def fixes(db: DuckDBPyConnection, cache: Path, fetch: bool, name: str) -> Iterator[Task]:
    # Only the Pro table has a language column. The others are split by language.
    column, args = ('repo_language', []) if name == 'pro' else ('?', [name.split('-')[1]])
    for repo, ident, base, issue, patch, language in query(
        db,
        list[tuple[str, str, str, str, str, str]],
        f'SELECT repo, instance_id, base_commit, problem_statement, patch, {column} FROM read_parquet(?)',
        *args,
        parquet(cache, name, fetch),
    ):
        result = extra_task(name, repo, ident, base, issue, language)
        result.patch = patch
        yield result


def fix_panel(
    db: DuckDBPyConnection, cache: Path, fetch: bool, sample: SampleMode, excluded: AbstractSet[str]
) -> Iterator[Task]:
    # A repository with a Q&A task belongs exclusively to that panel.
    atlas = query(
        db,
        list[tuple[str]],
        'SELECT DISTINCT lower(repository_url) FROM read_parquet(?)',
        parquet(cache, 'atlas', fetch),
    )
    names = ['pro', *('live-' + lang for lang in LANGUAGES)]
    sources = [('kotlin', kotlin(cache, fetch)), *((name, fixes(db, cache, fetch, name)) for name in names)]
    yield from panel(sources, excluded | {repo for (repo,) in atlas}, sample)


def qa(db: DuckDBPyConnection, cache: Path, fetch: bool, excluded: AbstractSet[str]) -> Iterator[Task]:
    for repo, ident, base, prompt, language, answer in query(
        db,
        list[tuple[str, str, str, str, str, str]],
        'SELECT repository_url, task_id, repository_base_commit, prompt, language, reference_answer '
        'FROM read_parquet(?) ORDER BY repository_url, task_id',
        parquet(cache, 'atlas', fetch),
    ):
        if repo.lower() not in excluded:
            result = extra_task('atlas', repo, ident, base, prompt, language)
            result.answer = answer
            yield result


def cases(cache: Path, fetch: bool = False, sample: SampleMode = 'balanced', suite: Suite = 'swe') -> Iterator[Task]:
    import duckdb

    with duckdb.connect(config={'threads': 1}) as db:
        match suite:
            case 'swe':
                yield from swe(db, cache, fetch, sample)
            case 'qa':
                yield from qa(db, cache, fetch, excluded_repos(db, cache, fetch))
            case 'fixes':
                yield from fix_panel(db, cache, fetch, sample, excluded_repos(db, cache, fetch))
            case _:
                assert_never(suite)


def excluded_repos(db: DuckDBPyConnection, cache: Path, fetch: bool) -> set[str]:
    """Repositories of the original suite, which the other suites never reuse."""
    return {row.repo.lower() for row in swe(db, cache, fetch, 'all')}
