"""Read the evaluation files written by the workload generators."""

import re
from collections.abc import Iterable
from pathlib import Path
from typing import TypedDict

from benchmarks.common.data import read_json


class Example(TypedDict):
    query: str
    query_shape: str


class Fixture(TypedDict):
    local_root: str
    examples: list[Example]


def load_fixture(path: Path) -> Fixture:
    return read_json(Fixture, path)


def patterns(examples: Iterable[Example]) -> list[str]:
    """Vary regex shape using generated identifier queries. No relevance labels are read."""
    result: list[str] = []
    for item in examples:
        if item['query_shape'] != 'identifier':
            continue
        match = re.fullmatch(r'where is ([a-z0-9_]+) defined', item['query'])
        if not match:
            raise ValueError('expected generated identifier queries')
        name = match[1]
        verb, tail = name.split('_', 1)
        result.append(
            [name, rf'\b{name}\b', rf'(?:{verb}|missing)_{tail}', rf'{verb}_[a-z]+_{tail.split("_", 1)[1]}'][
                len(result) % 4
            ]
        )
    return result


def search_bank(fixture: Fixture, regex: bool) -> list[str]:
    examples = fixture['examples']
    return patterns(examples) if regex else [example['query'] for example in examples]
