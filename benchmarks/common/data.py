"""Hashes, and JSON records validated and serialized by Pydantic, shared by every suite.

Validation of JSON is strict, as JSON types are: a string is never a number, and a boolean
is never an integer. Unknown fields survive so that older and newer files stay readable, and
optional fields that were never set stay absent when a record is written again.
"""

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from functools import cache
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from pydantic_core import ErrorDetails, to_json


class Record(BaseModel):
    """A JSON object. Optional fields default to None, and only fields that were set are written."""

    model_config = ConfigDict(extra='allow', validate_assignment=True)

    def has(self, name: str) -> bool:
        """Return whether the field was present in the input or assigned since."""
        return name in self.model_fields_set

    def dump(self) -> dict[str, Any]:
        """Return plain values for json.dumps, keeping floats such as inf as Python writes them."""
        return self.model_dump(exclude_unset=True)


def plain(value: object) -> object:
    """Serialize records inside any JSON value. Used as the json.dumps fallback."""
    if isinstance(value, BaseModel):
        return value.model_dump(exclude_unset=True)
    raise TypeError(f'{type(value).__name__} is not JSON serializable')


def sha256(data: str | bytes) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def json_sha256(value: object) -> str:
    """Hash a JSON value independently of its key order."""
    return sha256(json.dumps(value, sort_keys=True, default=plain))


def checksums(lines: Iterable[str], name: str = r'[\w.-]+') -> dict[str, str]:
    """Read a sha256sum manifest whose names all match a pattern."""
    entries: dict[str, str] = {}
    for line in lines:
        digest, entry = line.split()
        if entry in entries or not re.fullmatch(name, entry) or not re.fullmatch('[a-f0-9]{64}', digest):
            raise ValueError('invalid checksum manifest')
        entries[entry] = digest
    return entries


@cache
def cached_adapter(kind: type) -> TypeAdapter[object]:
    return TypeAdapter(kind)


def adapter[T](kind: type[T]) -> TypeAdapter[T]:
    """Build each schema once. functools.cache would erase the type parameter."""
    return cast(TypeAdapter[T], cached_adapter(kind))


def dumps(value: object, indent: int | None = None) -> str:
    """Format JSON as json.dumps does, serializing records through Pydantic."""
    return json.dumps(value, indent=indent, default=plain)


def location(error: ErrorDetails) -> str:
    """Render a field path such as lines[0][1], or nothing for the whole value."""
    path = ''.join(f'[{part}]' if isinstance(part, int) else f'.{part}' for part in error['loc'])
    return f'{path.removeprefix(".")}: ' if path else ''


def explain(error: ValidationError, where: str) -> ValueError:
    """Name the input and each invalid field with Pydantic's reason."""
    return ValueError('; '.join(f'{where}: {location(e)}{e["msg"]}' for e in error.errors(include_url=False)))


def parse_json[T](kind: type[T], raw: str | bytes, where: str = 'value') -> T:
    """Validate one JSON document as the given type, or raise ValueError where it differs."""
    try:
        return adapter(kind).validate_json(raw, strict=True, extra='allow')
    except ValidationError as error:
        raise explain(error, where) from None


def decode[T](kind: type[T], value: object, where: str = 'value') -> T:
    """Validate an already parsed JSON value exactly as if it were read from its JSON text."""
    try:
        raw = to_json(value)
    except ValueError as error:
        raise ValueError(f'{where} is not JSON: {error}') from None
    return parse_json(kind, raw, where)


def read_json[T](kind: type[T], path: Path) -> T:
    return parse_json(kind, path.read_bytes(), path.name)


def read_jsonl[T](kind: type[T], path: Path) -> Iterator[T]:
    """Decode each line and report the line number of a malformed row."""
    with path.open('rb') as stream:
        for number, line in enumerate(stream, 1):
            yield parse_json(kind, line, f'{path}:{number}')


def encode_jsonl(rows: Iterable[object]) -> bytes:
    """Encode rows as json.dumps does, so that hashed request bytes stay reproducible."""
    return ''.join(json.dumps(row, default=plain) + '\n' for row in rows).encode()
