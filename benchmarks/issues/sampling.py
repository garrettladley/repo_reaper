"""Assign repositories to splits and panels without reading any retrieval score."""

import re
import subprocess
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import assert_never

from benchmarks.common.cli import err
from benchmarks.common.data import sha256
from benchmarks.issues.models import Labels, SampleMode, Split, Task
from benchmarks.issues.patches import targets

PER_REPO = 6
LIVE_PROJECTS = 6
FIXES_PER_PROJECT = 2


def split(repo: str) -> Split:
    return 'dev' if int(sha256(repo), 16) % 3 == 0 else 'test'


def cohort(tasks: Iterable[Task], sample: SampleMode, cap: int = PER_REPO) -> list[Task]:
    """Order one repository's tasks by hashed ID, then take the capped sample or its complement."""
    ordered = sorted(tasks, key=lambda task: sha256(task.id))
    if len({task.id for task in ordered}) != len(ordered):
        raise ValueError('duplicate issue identifier')
    match sample:
        case 'balanced':
            return ordered[:cap]
        case 'remaining':
            return ordered[cap:]
        case 'all':
            return ordered
        case _:
            assert_never(sample)


def panel(
    sources: Iterable[tuple[str, Iterable[Task]]], excluded: AbstractSet[str], sample: SampleMode
) -> Iterator[Task]:
    """Lock each repository to its first source. Never select using retrieval scores."""
    seen = set(excluded)
    for name, tasks in sources:
        groups = defaultdict(list)
        for task in tasks:
            if task.repo not in seen and task.patch is not None and targets(task.patch):
                groups[task.repo].append(task)
        repos = sorted(groups, key=sha256)
        if name.startswith('live-'):
            repos = repos[:LIVE_PROJECTS]
        seen.update(repos)
        for repo in repos:
            yield from cohort(groups[repo], sample, FIXES_PER_PROJECT)


# Require an explicit relative path with a directory and a suffix. A missing
# mention is unknown evidence, so report this proxy separately from fixes.
PATH = re.compile(r'(?<![\w./-])(?:\./)?((?:[\w@.+-]+/)+[\w@.+-]+\.\w+)(?![\w/-])')


def references(prompt: str, answer: str, files: AbstractSet[str]) -> Labels:
    question = prompt.casefold()
    return {
        path: []
        for path in sorted(set(PATH.findall(answer)) & files)
        if path.rsplit('/', 1)[-1].casefold() not in question
    }


def questions(tasks: list[Task], git_dir: Callable[[str], Path]) -> list[Task]:
    """Replace each answer with the files it cites. Count all exclusions before ranking."""
    inventory: dict[tuple[str, str], set[str]] = {}
    selected: list[Task] = []
    for task in tasks:
        if task.answer is None:
            raise ValueError(f'question {task.id} has no answer')
        repo, base = task.repo, task.base
        if (repo, base) not in inventory:
            raw = subprocess.check_output(['git', '-C', git_dir(repo), 'ls-tree', '-rz', '--name-only', base])
            inventory[repo, base] = {path.decode('utf8', 'surrogateescape') for path in raw.split(b'\0')}
        labels = references(task.issue, task.answer, inventory[repo, base])
        if labels:
            question = task.model_dump(exclude_unset=True, exclude={'answer'}) | {'evidence': labels}
            selected.append(Task.model_validate(question))
    err.print(f'Q&A with unprompted path evidence: {len(selected)}/{len(tasks)}')
    return selected
