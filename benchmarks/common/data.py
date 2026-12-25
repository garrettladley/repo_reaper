"""Hashes and typed JSON input shared by every suite."""

import hashlib
import json
import re
from collections.abc import Iterable, Iterator, Mapping
from functools import cache
from pathlib import Path
from typing import Literal, TypeIs, Union, cast, get_args, get_origin, get_type_hints, is_typeddict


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
    return sha256(json.dumps(value, sort_keys=True))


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
def fields(kind: type) -> tuple[frozenset[str], Mapping[str, object]]:
    required = cast(frozenset[str], vars(kind)['__required_keys__'])
    return required, get_type_hints(kind)


def is_json_object(value: object) -> TypeIs[dict[str, object]]:
    return isinstance(value, dict) and all(isinstance(key, str) for key in value)


def convert(kind: object, value: object, where: str) -> object:
    """Check one value against a scalar, container or TypedDict annotation."""
    origin, args = get_origin(kind), get_args(kind)
    if kind is object:
        return value
    if origin is Union:
        if value is None and type(None) in args:
            return None
        options = [arg for arg in args if arg is not type(None)]
        if len(options) != 1:
            raise TypeError(f'only optional unions can be decoded, not {kind}')
        return convert(options[0], value, where)
    if origin is Literal:
        if value in args:
            return value
    elif origin is list:
        if isinstance(value, list):
            return [convert(args[0], item, f'{where}[{i}]') for i, item in enumerate(value)]
    elif origin is tuple:
        if isinstance(value, (list, tuple)) and len(value) == len(args):
            return tuple(
                convert(arg, item, f'{where}[{i}]') for i, (arg, item) in enumerate(zip(args, value, strict=True))
            )
    elif origin is dict:
        if isinstance(value, dict):
            return {key: convert(args[1], item, f'{where}.{key}') for key, item in value.items()}
    elif is_typeddict(kind):
        if is_json_object(value):
            required, hints = fields(kind)
            missing = required - value.keys()
            if missing:
                raise ValueError(f'{where} is missing {", ".join(sorted(missing))}')
            # Unknown fields survive so that older and newer files stay readable.
            return {
                key: convert(hints[key], item, f'{where}.{key}') if key in hints else item
                for key, item in value.items()
            }
    elif kind is float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value
    elif kind in (str, int, bool):
        if type(value) is kind:
            return value
    else:
        raise TypeError(f'cannot decode {kind}')
    raise ValueError(f'{where} has an unexpected value of type {type(value).__name__}')


def decode[T](kind: type[T], value: object, where: str = 'value') -> T:
    """Return parsed JSON as the given type, or raise ValueError where it differs."""
    return cast(T, convert(kind, value, where))


def parse_json[T](kind: type[T], raw: str | bytes) -> T:
    return decode(kind, json.loads(raw))


def read_json[T](kind: type[T], path: Path) -> T:
    return decode(kind, json.loads(path.read_bytes()), path.name)


def read_jsonl[T](kind: type[T], path: Path) -> Iterator[T]:
    """Decode each line and report the line number of a malformed row."""
    with path.open('rb') as stream:
        for number, line in enumerate(stream, 1):
            try:
                yield parse_json(kind, line)
            except ValueError as error:
                raise ValueError(f'{path}:{number}: {error}') from error


def encode_jsonl(rows: Iterable[object]) -> bytes:
    return ''.join(json.dumps(row) + '\n' for row in rows).encode()
