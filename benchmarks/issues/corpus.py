"""Fetch base revisions and materialize them as isolated trees of regular text files."""

import os
import subprocess
import tempfile
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from pathlib import Path

from benchmarks.common.cli import err, out
from benchmarks.common.data import dumps, read_json
from benchmarks.issues.models import Labels, Prepared, Revision, Task, TreeSize
from benchmarks.issues.patches import targets
from benchmarks.issues.queries import ripgrep, searches

MAX_BYTES = 1024 * 1024
CORPUS_POLICY = 'isolated-text-v1'
# A mirror changes only the fetch URL. The task still pins the original commit.
MIRRORS = {'societe-generale/github-crawler': 'PCDevSecOps/societe-generale-github-crawler'}


def git_dir(cache: Path, repo: str) -> Path:
    return cache / 'sources' / (repo.replace('/', '__') + '.git')


def task_dir(cache: Path, task: Revision) -> Path:
    return cache / f'trees-{MAX_BYTES}' / task.base


def fetch_bases(cache: Path, repo: str, tasks: Iterable[Revision]) -> None:
    dest = git_dir(cache, repo)
    if not dest.exists():
        subprocess.run(['git', 'init', '--bare', '-q', dest], check=True)
    git = ['git', '-C', str(dest)]
    known = subprocess.check_output(
        [*git, 'for-each-ref', '--format=%(objectname)', 'refs/tasks/'], text=True
    ).splitlines()
    missing = sorted({task.base for task in tasks}.difference(known))
    if not missing:
        return
    err.print(f'{repo}: fetching {len(missing)} base revisions')
    subprocess.run(
        [
            *git,
            '-c',
            'fetch.fsckObjects=true',
            '-c',
            'pack.threads=2',
            'fetch',
            '-q',
            '--depth=1',
            '--no-tags',
            '--no-recurse-submodules',
            f'https://github.com/{MIRRORS.get(repo, repo)}.git',
            *(f'{sha}:refs/tasks/{sha}' for sha in missing),
        ],
        check=True,
        env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'},
    )


def is_text(data: bytes) -> bool:
    try:
        data.decode('utf8')
    except UnicodeDecodeError:
        return False
    return b'\0' not in data


def materialize(repo: Path, base: str, root: Path) -> TreeSize:
    """Write regular UTF-8 source blobs without checkout filters, links or executable bits."""
    git = ['git', '-C', str(repo)]
    tree = subprocess.check_output([*git, 'ls-tree', '-rlz', base])
    count = size = 0
    with subprocess.Popen([*git, 'cat-file', '--batch'], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as reader:
        assert reader.stdin and reader.stdout
        for entry in tree.split(b'\0'):
            if not entry:
                continue
            meta, path = entry.split(b'\t', 1)
            mode, kind, sha, length = meta.split()
            if kind != b'blob' or mode not in (b'100644', b'100755') or int(length) > MAX_BYTES or not is_text(path):
                continue
            relative = path.decode('utf8')
            if any(part.lower() in ('', '.', '..', '.git') for part in relative.split('/')):
                raise ValueError('invalid tree entry')
            reader.stdin.write(sha + b'\n')
            reader.stdin.flush()
            if reader.stdout.readline().split() != [sha, kind, length]:
                raise ValueError('unexpected blob header')
            data = reader.stdout.read(int(length))
            if len(data) != int(length) or reader.stdout.read(1) != b'\n':
                raise ValueError('incomplete blob')
            if not is_text(data) or Path(relative).name in {'.gitignore', '.ignore', '.rgignore'}:
                continue
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as file:
                file.write(data)
            count += 1
            size += len(data)
        reader.stdin.close()
        if reader.wait() != 0:
            raise RuntimeError('git cat-file failed')
    return TreeSize(files=count, bytes=size)


def prepare(cache: Path, task: Task, dest: Path | None = None) -> None:
    """Materialize a tree once, then save the queries, labels and ripgrep baseline for a task."""
    dest = dest or task_dir(cache, task)
    root = dest / 'tree'
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as work:
            staging = Path(work)
            (staging / 'tree').mkdir()
            written = materialize(git_dir(cache, task.repo), task.base, staging / 'tree')
            (staging / 'size.json').write_text(dumps(written))
            staging.rename(dest)
    queries, literals = searches(task.issue)
    candidates = ripgrep(root, literals)
    labels = labels_of(task)
    if not labels:
        raise ValueError(f'no pre-existing patch targets for {task.id}')
    size = read_json(TreeSize, dest / 'size.json')
    data = Prepared(
        queries=queries,
        literals=literals,
        relevant=labels,
        rg=candidates[:10],
        candidates=len(candidates),
        candidate_hits=len(set(candidates) & labels.keys()),
        missing=sorted(path for path in labels if not (root / path).is_file()),
        files=size.files,
        bytes=size.bytes,
    )
    prepared_path(dest, task).write_text(dumps(data))
    out.print(task.id, data.files, data.bytes, 'excluded targets:', str(data.missing))


def labels_of(task: Task) -> Labels:
    """Cited files of a question, or the pre-existing files that a fix changes."""
    if task.evidence is not None:
        return task.evidence
    if task.patch is None:
        raise ValueError(f'no patch or evidence for {task.id}')
    return targets(task.patch)


def prepared_path(dest: Path, task: Revision) -> Path:
    return dest / f'{task.id}.json'


@contextmanager
def evaluation_tree(cache: Path, task: Task, transient: bool) -> Generator[Path]:
    """Reuse a prepared input or materialize one private revision for all variants."""
    dest = task_dir(cache, task)
    if not transient or prepared_path(dest, task).is_file():
        yield dest
        return
    with tempfile.TemporaryDirectory(dir=cache) as temporary:
        dest = Path(temporary) / task.base
        prepare(cache, task, dest)
        yield dest


def isolated_environment(dest: Path) -> dict[str, str]:
    """Stop ancestor Git discovery outside the input and suppress global excludes."""
    # Older binaries always enable Git ignores in evaluation mode, even
    # with the flag disabled. An empty sibling of tree is a walk boundary.
    boundary = (dest / '.git').absolute()
    boundary.mkdir(exist_ok=True)
    if boundary.is_symlink() or any(boundary.iterdir()):
        raise ValueError('expected an empty benchmark boundary')
    return {**os.environ, 'HOME': str(boundary), 'XDG_CONFIG_HOME': str(boundary)}
