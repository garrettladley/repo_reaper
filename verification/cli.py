"""Typer apps and Rich consoles shared by the verification entry points.

Tool logs stream to stdout as plain text. Rich renders only the lines these scripts write themselves:
steps on `out`, and errors on `err`. Off a terminal, as in pipes and CI, it writes them without ANSI codes.
"""

from collections.abc import Callable
from typing import NoReturn

import typer
from rich.console import Console

out = Console(highlight=False, markup=False, emoji=False, soft_wrap=True)
err = Console(stderr=True, highlight=False, markup=False, emoji=False, soft_wrap=True)

HELP = {'help_option_names': ['-h', '--help']}


def command(function: Callable[..., object], doc: str | None = None) -> typer.Typer:
    """Wrap one function as a single-command app, documented by the module docstring."""
    app = typer.Typer(
        help=doc, add_completion=False, pretty_exceptions_enable=False, no_args_is_help=False, context_settings=HELP
    )
    app.command(help=doc or function.__doc__, context_settings=HELP)(function)
    return app


def step(message: str) -> None:
    """Announce a stage of a long run, in bold on a terminal."""
    out.print(f'\n==> {message}', style='bold' if out.is_terminal else None)


def fail(message: str, code: int = 1) -> NoReturn:
    """Report an error on stderr and stop with an exit status."""
    err.print(f'error: {message}', style='bold red' if err.is_terminal else None)
    raise typer.Exit(code)
