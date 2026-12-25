"""Typer apps, Rich consoles and option types shared by the command-line entry points.

Machine-readable results go to stdout through `emit`, unchanged by Rich. Rich renders only
human output: reports on `out`, and diagnostics and progress on `err`. Off a terminal, as in
pipes and CI, Rich writes plain text without ANSI codes, and progress bars stay hidden.
"""

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Annotated, NoReturn, TextIO

import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.text import Text

from benchmarks.common.data import dumps

BINARY = Path('target/release/rr')

out = Console(highlight=False, markup=False, emoji=False, soft_wrap=True)
err = Console(stderr=True, highlight=False, markup=False, emoji=False, soft_wrap=True)

Runs = Annotated[int, typer.Option(min=1, help='timed samples per command')]
Binary = Annotated[Path, typer.Option(help='rr executable to time')]
Baseline = Annotated[str | None, typer.Option(help='interleave this binary using the same arguments')]


def command(function: Callable[..., object], doc: str | None = None, *, extra_args: bool = False) -> typer.Typer:
    """Wrap one function as a single-command app, documented by the module docstring."""
    app = group(doc)
    settings: dict[str, object] = {'help_option_names': ['-h', '--help']}
    if extra_args:
        settings |= {'allow_extra_args': True, 'ignore_unknown_options': True}
    app.command(help=doc or function.__doc__, context_settings=settings)(function)
    return app


def group(doc: str | None) -> typer.Typer:
    """Create an app without completion installers or decorated tracebacks."""
    return typer.Typer(
        help=doc,
        add_completion=False,
        pretty_exceptions_enable=False,
        no_args_is_help=False,
        context_settings={'help_option_names': ['-h', '--help']},
    )


def fail(message: str, code: int = 1) -> NoReturn:
    """Report an error on stderr and stop with an exit status."""
    err.print(f'error: {message}', style='bold red' if err.is_terminal else None)
    raise typer.Exit(code)


def emit(value: object, *, indent: int | None = None, file: TextIO | None = None, flush: bool = False) -> None:
    """Write one JSON document to stdout or a stream, byte for byte as json.dumps formats it."""
    print(dumps(value, indent), file=file, flush=flush)


def table(header: Sequence[object], rows: Iterable[Sequence[object]], console: Console = out) -> None:
    """Print a borderless table, left-aligning the first column and right-aligning the rest."""
    grid = Table(box=None, header_style='bold', pad_edge=True, show_edge=False)
    for i, name in enumerate(header):
        grid.add_column(str(name), justify='left' if i == 0 else 'right', no_wrap=True)
    for row in rows:
        grid.add_row(*(str(cell) for cell in row))
    if console.is_terminal:
        console.print(grid)
        return
    # Off a terminal, render at the table's natural width so that logs keep whole cells and one line per row.
    unbounded = console.options.update(width=1 << 16, max_width=1 << 16)
    for line in console.render_lines(grid, unbounded.update_width(console.measure(grid, options=unbounded).maximum)):
        text = Text()
        for segment in line:
            text.append(segment.text, segment.style)
        text.rstrip()
        console.print(text, crop=False)


def progress(console: Console = err) -> Progress:
    """Count completed items on a terminal. Disabled elsewhere, and refreshed only on update."""
    return Progress(
        TextColumn('{task.description}'),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
        transient=True,
        auto_refresh=False,
        disable=not console.is_terminal,
    )
