"""Check public examples, including items re-exported from private modules."""
import argparse
from collections.abc import Iterator
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Optional, TypedDict

TARGET = Path('target/doc-check')
KINDS = {'struct', 'enum', 'union', 'trait', 'function', 'macro'}
FENCE = re.compile(r'^[ \t]*(```|~~~)([^\n]*)\n(.*?)^[ \t]*\1[ \t]*$', re.M | re.S)
RUST = re.compile(r'(?:rust|should_panic|compile_fail|standalone_crate|edition[0-9]+)')
SKIPPED = re.compile(r'//[/!][ \t]*(?:```|~~~)[^\n]*\b(?:ignore|no_run)\b')


class Target(TypedDict):
    name: str
    kind: list[str]
    doc: bool
    doctest: bool


class Package(TypedDict):
    name: str
    targets: list[Target]


class Span(TypedDict):
    filename: str
    begin: list[int]


class Item(TypedDict):
    id: int
    name: Optional[str]
    docs: Optional[str]
    span: Optional[Span]
    inner: dict[str, object]


def has_example(docs: Optional[str]) -> bool:
    for _, language, code in FENCE.findall(docs or ''):
        flags = language.replace(',', ' ').split()
        if code.strip() and all(RUST.fullmatch(flag) for flag in flags):
            return True
    return False


def missing_examples(path: Path) -> Iterator[str]:
    """A trait implementation inherits the examples on the trait's methods."""
    doc = json.loads(path.read_bytes())
    items: dict[str, Item] = doc['index']
    root = items[str(doc['root'])]
    inherited: set[int] = set()
    for item in items.values():
        impl = item['inner'].get('impl')
        if isinstance(impl, dict) and impl['trait'] is not None:
            inherited.update(impl['items'])

    for item in items.values():
        if item is not root and not KINDS.intersection(item['inner']):
            continue
        if item['id'] in inherited or has_example(item['docs']):
            continue
        span = item['span']
        location = f"{span['filename']}:{span['begin'][0]}" if span else str(path)
        yield f"{location}: {item['name']}"


def libraries(packages: list[Package], crate: str) -> dict[str, str]:
    """Map workspace package names to their rustdoc output names."""
    selected: dict[str, str] = {}
    for package in packages:
        for target in package['targets']:
            if not {'lib', 'proc-macro', 'rlib'}.intersection(target['kind']):
                continue
            name = package['name']
            if not target['doc'] or not target['doctest']:
                raise SystemExit(f'error: {name} must enable documentation and doctests')
            if not crate or name == f'repo-reaper-{crate}':
                selected[name] = target['name']
    if not selected:
        raise SystemExit(f'error: no matching workspace library for {crate!r}')
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(prog='just doc-check', description=__doc__)
    parser.add_argument('crate', nargs='?', default='', help='short crate name, e.g. ranking')
    args = parser.parse_args()
    output = subprocess.run(['cargo', 'metadata', '--locked', '--no-deps', '--format-version', '1'],
                            check=True, stdout=subprocess.PIPE)
    selected = libraries(json.loads(output.stdout)['packages'], args.crate)
    for source in Path('crates').glob('*/src/**/*.rs'):
        text = source.read_text(encoding='utf-8')
        if match := SKIPPED.search(text):
            line = text.count('\n', 0, match.start()) + 1
            raise SystemExit(f'{source}:{line}: examples must run')

    flags = '-Zunstable-options --output-format json -Dmissing_docs -Dwarnings'
    subprocess.run(['cargo', '+nightly', 'doc', '--locked', '--no-deps', '--all-features',
                    '--target-dir', TARGET, *(f'-p{name}' for name in selected)],
                   env={**os.environ, 'RUSTDOCFLAGS': flags}, check=True)
    missing = [error for name in selected.values()
               for error in missing_examples(TARGET / 'doc' / f'{name}.json')]
    if missing:
        raise SystemExit('error: public items without an example:\n' + '\n'.join(sorted(missing)))


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode)
