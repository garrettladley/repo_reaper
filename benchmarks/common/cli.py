"""Argument types and defaults shared by the command-line entry points."""

import argparse
from pathlib import Path

BINARY = Path('target/release/rr')


def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError('expected a positive number')
    return value


def add_runs(parser: argparse.ArgumentParser, default: int = 7) -> None:
    parser.add_argument('--runs', type=positive, default=default, help='timed samples per command')
