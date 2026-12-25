"""Check public examples, including items re-exported from private modules."""

import os
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

import typer
from pydantic import BaseModel, ConfigDict

from verification.cli import command, err, fail

TARGET = Path('target/doc-check')
KINDS = {'struct', 'enum', 'union', 'trait', 'function', 'macro'}
FENCE = re.compile(r'^[ \t]*(```|~~~)([^\n]*)\n(.*?)^[ \t]*\1[ \t]*$', re.MULTILINE | re.DOTALL)
RUST = re.compile(r'(?:rust|should_panic|compile_fail|standalone_crate|edition[0-9]+)')
SKIPPED = re.compile(r'//[/!][ \t]*(?:```|~~~)[^\n]*\b(?:ignore|no_run)\b')


class Model(BaseModel):
    """Strictly typed fields of a Cargo or rustdoc document, ignoring the rest."""

    model_config = ConfigDict(extra='allow', strict=True)


class Target(Model):
    name: str
    kind: list[str]
    doc: bool
    doctest: bool


class Package(Model):
    name: str
    targets: list[Target]


class Metadata(Model):
    packages: list[Package]


class Span(Model):
    filename: str
    begin: list[int]


class Implementation(Model):
    trait: object | None
    items: list[int]


class Item(Model):
    id: int
    name: str | None
    docs: str | None
    span: Span | None
    inner: dict[str, object]


class Crate(Model):
    root: int
    index: dict[str, Item]


def has_example(docs: str | None) -> bool:
    for _, language, code in FENCE.findall(docs or ''):
        flags = language.replace(',', ' ').split()
        if code.strip() and all(RUST.fullmatch(flag) for flag in flags):
            return True
    return False


def missing_examples(path: Path) -> Iterator[str]:
    """A trait implementation inherits the examples on the trait's methods."""
    doc = Crate.model_validate_json(path.read_bytes())
    items = doc.index
    root = items[str(doc.root)]
    inherited: set[int] = set()
    for item in items.values():
        if 'impl' not in item.inner:
            continue
        impl = Implementation.model_validate(item.inner['impl'])
        if impl.trait is not None:
            inherited.update(impl.items)

    for item in items.values():
        if item is not root and not KINDS.intersection(item.inner):
            continue
        if item.id in inherited or has_example(item.docs):
            continue
        span = item.span
        location = f'{span.filename}:{span.begin[0]}' if span else str(path)
        yield f'{location}: {item.name}'


def libraries(packages: list[Package], crate: str) -> dict[str, str]:
    """Map workspace package names to their rustdoc output names."""
    selected: dict[str, str] = {}
    for package in packages:
        for target in package.targets:
            if not {'lib', 'proc-macro', 'rlib'}.intersection(target.kind):
                continue
            name = package.name
            if not target.doc or not target.doctest:
                fail(f'{name} must enable documentation and doctests')
            if not crate or name == f'repo-reaper-{crate}':
                selected[name] = target.name
    if not selected:
        fail(f'no matching workspace library for {crate!r}')
    return selected


def check(crate: str) -> None:
    output = subprocess.run(
        ['cargo', 'metadata', '--locked', '--no-deps', '--format-version', '1'], check=True, stdout=subprocess.PIPE
    )
    selected = libraries(Metadata.model_validate_json(output.stdout).packages, crate)
    for source in Path('crates').glob('*/src/**/*.rs'):
        text = source.read_text(encoding='utf-8')
        if match := SKIPPED.search(text):
            line = text.count('\n', 0, match.start()) + 1
            err.print(f'{source}:{line}: examples must run')
            raise typer.Exit(1)

    flags = '-Zunstable-options --output-format json -Dmissing_docs -Dwarnings'
    subprocess.run(
        [
            'cargo',
            '+nightly',
            'doc',
            '--locked',
            '--no-deps',
            '--all-features',
            '--target-dir',
            TARGET,
            *(f'-p{name}' for name in selected),
        ],
        env={**os.environ, 'RUSTDOCFLAGS': flags},
        check=True,
    )
    missing = [error for name in selected.values() for error in missing_examples(TARGET / 'doc' / f'{name}.json')]
    if missing:
        fail('public items without an example:\n' + '\n'.join(sorted(missing)))


def main(crate: Annotated[str, typer.Argument(help='short crate name, e.g. ranking')] = '') -> None:
    try:
        check(crate)
    except subprocess.CalledProcessError as error:
        raise typer.Exit(error.returncode) from error


app = command(main, __doc__)

if __name__ == '__main__':
    app(prog_name='just doc-check')
