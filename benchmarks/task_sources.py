"""Reproducible panels of pre-fix issues and repository questions.

Read benchmark records and Git blobs as data. No build, solution, verifier,
repository hook or environment setup from a benchmark is executed.
"""
from collections import defaultdict
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from issues import targets

PRO = ('ScaleAI/SWE-bench_Pro', '2d52cb3df914a3fcf80c7f66738b3a88ae37fc50')
LIVE = ('SWE-bench-Live/MultiLang', 'dd79647e74fd1db6297b636edbed3a528bf0ef05')
ATLAS = ('ArtificialAnalysis/SWE-Atlas-QnA-AA', '1f28d51b6e191e9f2bfdc22b09d92eecdab6654e')
KOTLIN = '5558009c15c1b2c316104f04258f18b7df4753a3'
LANGUAGES = ('c', 'cpp', 'cs', 'go', 'java', 'js', 'rust', 'ts')
LIVE_PROJECTS = 6
FIXES_PER_PROJECT = 2
# The upstream repository is unavailable. Fetch the same pinned Git object.
MIRRORS = {'societe-generale/github-crawler': 'PCDevSecOps/societe-generale-github-crawler'}
FILES = {
    'pro': (*PRO, 'default/test'),
    'atlas': (*ATLAS, 'test'),
    **{'live-' + lang: (*LIVE, lang) for lang in LANGUAGES},
}


def checksum(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            sha.update(block)
    return sha.hexdigest()


def parquet(cache, name, fetch):
    repo, rev, split = FILES[name]
    path = cache / (name + '.parquet')
    manifest = Path(__file__).with_suffix('.sha256')
    hashes = {file: sha for sha, file in (line.split() for line in manifest.read_text().splitlines())}
    expected = hashes[path.name]
    if fetch and not path.exists():
        url = f'https://huggingface.co/datasets/{repo}/resolve/{rev}/data/{split}-00000-of-00001.parquet'
        with tempfile.TemporaryDirectory(dir=cache) as work:
            download = Path(work) / path.name
            subprocess.run(['curl', '-fsSL', '--retry', '3', url, '-o', download], check=True)
            if checksum(download) != expected:
                raise ValueError(f'unexpected dataset hash for {name}')
            download.rename(path)
    elif checksum(path) != expected:
        raise ValueError(f'unexpected dataset hash for {name}')
    return str(path)


def task(source, repo, ident, base, issue, language, **labels):
    if (not re.fullmatch(r'[\w.-]+/[\w.-]+', repo, flags=re.ASCII)
            or any(part in ('.', '..') for part in repo.split('/'))
            or not re.fullmatch('[a-zA-Z0-9_.-]+', ident)
            or not re.fullmatch('[0-9a-f]{40}', base)
            or not issue.strip() or '\0' in issue):
        raise ValueError(f'invalid task metadata for {ident!r}')
    return dict(dataset=source, repo=repo.lower(), id=source + '-' + ident, base=base,
                issue=issue, language=language.lower(), **labels)


def kotlin(cache, fetch):
    path = cache / 'kotlin.git'
    git = ['git', '-C', path]
    if fetch and not path.exists():
        subprocess.run(['git', 'init', '--bare', '-q', path], check=True)
    if fetch and subprocess.run([*git, 'cat-file', '-e', KOTLIN], stderr=subprocess.DEVNULL).returncode:
        # The environment images and large archives are unnecessary.
        subprocess.run([*git, '-c', 'fetch.fsckObjects=true', '-c', 'pack.threads=1', 'fetch',
                        '-q', '--no-tags', '--depth=1', '--filter=blob:limit=262144',
                        'https://github.com/Kotlin/kotlin-swe-bench.git',
                        KOTLIN + ':refs/tasks/collection'], check=True)
    root = 'tasks/benchmark_2.0'
    entries = subprocess.check_output([*git, 'ls-tree', '--name-only', KOTLIN + ':' + root],
                                      text=True).splitlines()
    if len(entries) != 71:
        raise ValueError('incomplete Kotlin benchmark')
    for entry in entries:
        def read(name):
            return subprocess.check_output([*git, 'cat-file', 'blob', f'{KOTLIN}:{root}/{entry}/{name}']).decode()
        # Parse only the literal provenance fields from the pinned release.
        owner, = re.findall(r'^repository_url = "https://github.com/([^"]+)"$', read('task.toml'), re.M)
        base, = re.findall(r'^git checkout ([a-f0-9]{40})$', read('environment/debug/prepare.sh'), re.M)
        yield task('kotlin', owner, entry, base, read('instruction.md'), 'kotlin',
                   patch=read('solution/fix.patch'))


def fixes(db, cache, fetch, name):
    lang = 'repo_language' if name == 'pro' else '?'
    args = [] if name == 'pro' else [name.split('-')[1]]
    query = ('SELECT repo, instance_id, base_commit, problem_statement, patch, '
             + lang + ' FROM read_parquet(?)')
    for repo, ident, base, issue, patch, language in db.execute(
            query, [*args, parquet(cache, name, fetch)]).fetchall():
        yield task(name, repo, ident, base, issue, language, patch=patch)


def key(value):
    return hashlib.sha256(value.encode()).digest()


def panel(sources, excluded, sample):
    """Lock each repository to its first source. Never select using retrieval scores."""
    if sample not in ('balanced', 'remaining', 'all'):
        raise ValueError('unknown sampling rule')
    seen = set(excluded)
    for name, rows in sources:
        groups = defaultdict(list)
        for row in rows:
            if row['repo'] not in seen and targets(row['patch']):
                groups[row['repo']].append(row)
        repos = sorted(groups, key=key)
        if name.startswith('live-'):
            repos = repos[:LIVE_PROJECTS]
        seen.update(repos)
        for repo in repos:
            group = sorted(groups[repo], key=lambda row: key(row['id']))
            if len({row['id'] for row in group}) != len(group):
                raise ValueError(f'duplicate task in {repo}')
            if sample == 'balanced':
                group = group[:FIXES_PER_PROJECT]
            elif sample == 'remaining':
                group = group[FIXES_PER_PROJECT:]
            yield from group


def extra(cache, fetch, sample, excluded, suite):
    import duckdb

    with duckdb.connect(config={'threads': 1}) as db:
        if suite == 'qa':
            query = ('SELECT repository_url, task_id, repository_base_commit, prompt, '
                     'language, reference_answer FROM read_parquet(?) ORDER BY repository_url, task_id')
            for repo, ident, base, prompt, language, answer in db.execute(
                    query, [parquet(cache, 'atlas', fetch)]).fetchall():
                if repo.lower() not in excluded:
                    yield task('atlas', repo, ident, base, prompt, language, answer=answer)
            return
        if suite != 'fixes':
            raise ValueError('unknown task suite')
        # A repository with a Q&A task belongs exclusively to that panel.
        atlas = db.execute('SELECT DISTINCT lower(repository_url) FROM read_parquet(?)',
                           [parquet(cache, 'atlas', fetch)]).fetchall()
        excluded = excluded.union(repo for repo, in atlas)
        sources = [('kotlin', kotlin(cache, fetch)), ('pro', fixes(db, cache, fetch, 'pro'))]
        for lang in LANGUAGES:
            name = 'live-' + lang
            sources.append((name, fixes(db, cache, fetch, name)))
        yield from panel(sources, excluded, sample)


# Require an explicit relative path with a directory and a suffix. A missing
# mention is unknown evidence, so report this proxy separately from fixes.
PATH = re.compile(r'(?<![\w./-])(?:\./)?((?:[\w@.+-]+/)+[\w@.+-]+\.\w+)(?![\w/-])')


def references(prompt, answer, files):
    question = prompt.casefold()
    return {path: [] for path in sorted(set(PATH.findall(answer)) & files)
            if path.rsplit('/', 1)[-1].casefold() not in question}


def questions(rows, git_dir):
    """Hold answers outside the search inputs. Count all exclusions before ranking."""
    inventory = {}
    selected = []
    for row in rows:
        repo, base = row['repo'], row['base']
        if (repo, base) not in inventory:
            raw = subprocess.check_output(['git', '-C', git_dir(repo), 'ls-tree', '-rz', '--name-only', base])
            inventory[repo, base] = {path.decode('utf8', 'surrogateescape') for path in raw.split(b'\0')}
        labels = references(row['issue'], row['answer'], inventory[repo, base])
        if labels:
            selected.append({k: v for k, v in row.items() if k != 'answer'} | {'evidence': labels})
    print(f'Q&A with unprompted path evidence: {len(selected)}/{len(rows)}', file=sys.stderr)
    return selected
