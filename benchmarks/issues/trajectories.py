"""Extract simple grep arguments from a pinned run. Never execute a recorded command."""

import re
import shlex
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import TypedDict

from benchmarks.common.data import checksums, parse_json, sha256
from benchmarks.issues.models import Task

RUN = '20250726_mini-v1.0.0_gpt-4.1-2025-04-14'
BASE = f'https://swe-bench-submissions.s3.amazonaws.com/bash-only/{RUN}/trajs'
INSTANCE = r'[a-zA-Z0-9_.-]+__[a-zA-Z0-9_.-]+-\d+'
DIGESTS = checksums(Path(__file__).with_suffix('.sha256').read_text().splitlines(), INSTANCE)


class OptionalMessage(TypedDict, total=False):
    role: str


class Message(OptionalMessage):
    content: str


class Trace(TypedDict):
    instance_id: str
    messages: list[Message]


def recorded_tasks(selected: Iterable[Task]) -> list[Task]:
    verified = [task for task in selected if task['dataset'] == 'verified']
    if any(task['id'] not in DIGESTS for task in verified):
        raise ValueError('missing trajectory in manifest')
    return verified


def checked(cache: Path, name: str, fetch: bool = False) -> list[Message]:
    expected = DIGESTS.get(name)
    if expected is None:
        raise ValueError('unknown trajectory')
    path = cache / 'actions' / (name + '.json')
    download = fetch and not path.is_file()
    raw = (
        subprocess.check_output(
            [
                'curl',
                '--proto',
                '=https',
                '-fsS',
                '--max-filesize',
                '4194304',
                '--max-time',
                '45',
                '--retry',
                '2',
                f'{BASE}/{name}/{name}.traj.json',
            ],
        )
        if download
        else path.read_bytes()
    )
    if sha256(raw) != expected:
        raise ValueError(f'unexpected trajectory hash for {name}')
    if download:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(raw)
    trace = parse_json(Trace, raw)
    if trace['instance_id'] != name:
        raise ValueError(f'unexpected instance for {name}')
    return trace['messages']


def read_only(argv: list[str]) -> bool:
    if not argv:
        return False
    command, *args = argv
    if command in ('ls', 'nl', 'cat', 'head', 'tail', 'pwd'):
        return True
    if command == 'sed':
        return len(args) >= 2 and args[0] == '-n' and bool(re.fullmatch(r'\d+(?:,\d+)?p', args[1]))
    if command == 'find':
        return not any(a.startswith(('-exec', '-delete', '-ok', '-fprint')) for a in args)
    return False


def pattern(args: list[str]) -> str | None:
    """Discard paths, option values, regex syntax and multi-pattern requests."""
    explicit: list[str] = []
    positional: list[str] = []
    tokens = iter(args)
    for token in tokens:
        if token == '-e':
            explicit.append(next(tokens, ''))
        elif re.fullmatch('-[inrwREHFh]+', token) or token.startswith(('--exclude=', '--exclude-dir=')):
            continue
        elif token.startswith('-'):
            return None
        else:
            positional.append(token)
    if len(explicit) > 1:
        return None
    word = next(iter(explicit or positional), '')
    if re.fullmatch(r'[\w-][\w -]{1,95}', word) and word.strip():
        return word
    return None


def probes(messages: Iterable[Message]) -> list[str]:
    """Take up to three distinct literals from the initial read-only prefix."""
    words: list[str] = []
    for message in messages:
        if message.get('role') != 'assistant':
            continue
        blocks = re.findall(r'\x60{3}bash[ \t]*\n(.*?)\x60{3}', message['content'], re.DOTALL)
        if len(blocks) != 1:
            break
        action = blocks[0].strip()
        if re.search(r'[\n\r<>$;&\x60]', action):
            break
        try:
            first, *rest = [shlex.split(part) for part in action.split('|')]
        except ValueError:
            break
        if not first or not all(map(read_only, rest)):
            break
        if first[0] == 'grep':
            word = pattern(first[1:])
            if word is not None and word not in words:
                words.append(word)
                if len(words) == 3:
                    break
        elif not read_only(first):
            break
    return words
