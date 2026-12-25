"""Time a command, optionally against a baseline binary with the same arguments."""

from pathlib import Path
from typing import Annotated

import typer

from benchmarks.common.cli import Baseline, Runs, emit, group
from benchmarks.common.process import Measurement, interleave


def main(
    ctx: typer.Context,
    runs: Runs = 7,
    baseline: Baseline = None,
    input: Annotated[Path | None, typer.Option(help='rewind this file before each process reads stdin')] = None,
    first_byte: Annotated[bool, typer.Option('--first-byte', help='time first stdout byte via a pipe')] = False,
) -> None:
    # Everything from the first argument that is not one of these options is the timed command, untouched.
    command = list(ctx.args)
    if not command:
        ctx.fail('expected a command')
    if command[0].startswith('-') and command[0] != '-':
        ctx.fail(f'unrecognized arguments: {" ".join(command)}')
    commands = [command]
    if baseline is not None:
        commands.insert(0, [baseline, *command[1:]])

    def samples(fd: int | None = None) -> list[Measurement]:
        interleave(commands, 1, fd, first_byte)
        return interleave(commands, runs, fd, first_byte)

    if input:
        with input.open('rb') as stream:
            results = samples(stream.fileno())
    else:
        results = samples()
    for argv, measures in zip(commands, results, strict=True):
        emit(dict(command=argv, **measures.dump()))


app = group(__doc__)
# Stop parsing options at the timed command, as argparse.REMAINDER did, so that its own flags pass through.
app.command(
    help=__doc__,
    context_settings={
        'help_option_names': ['-h', '--help'],
        'allow_extra_args': True,
        'ignore_unknown_options': True,
        'allow_interspersed_args': False,
    },
)(main)

if __name__ == '__main__':
    app()
