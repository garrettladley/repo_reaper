"""Local issue-to-code retrieval. No builds, installs or tests in the target repositories."""

import itertools
import subprocess
from pathlib import Path
from typing import Annotated, Literal, Self, assert_never

import typer
from pydantic import BaseModel, ConfigDict, PositiveInt, ValidationError, model_validator

from benchmarks.common.cli import BINARY, command, fail, out
from benchmarks.issues import trajectories
from benchmarks.issues.corpus import fetch_bases, git_dir, prepare
from benchmarks.issues.datasets import cases
from benchmarks.issues.models import RunConfig, SampleMode, Split, Strategy, Suite, Task, Transport
from benchmarks.issues.runner import run
from benchmarks.issues.sampling import questions, split

Action = Literal['fetch', 'list', 'prepare', 'run', 'agent']


class Args(BaseModel):
    """Parsed options, with the rules that relate them."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    action: Action
    cache: Path
    split: Split
    suite: Suite
    sample: SampleMode
    repo: list[str]
    binary: Path
    algo: str | None
    output: Path | None
    resume: bool
    formats: bool
    transient: bool
    reference: tuple[Path, Path] | None
    probes: Strategy
    transport: Transport
    timeout: int
    lines: PositiveInt | None
    context_lines: PositiveInt | None

    @model_validator(mode='after')
    def compatible(self) -> Self:
        action, probes = self.action, self.probes
        rules = [
            (self.lines is not None and self.context_lines is not None, '--lines and --context-lines are exclusive'),
            (self.formats and (action != 'run' or probes != 'fixed'), '--formats requires run with fixed probes'),
            (self.transient and action not in ('run', 'agent'), '--transient requires run or agent'),
            (self.reference is not None and action != 'run', '--reference requires run'),
            (self.transport != 'lines' and action != 'agent', '--transport paths requires agent'),
            (
                probes != 'fixed' and action not in ('fetch', 'run', 'agent'),
                '--probes is only valid with fetch, run and agent',
            ),
            (probes == 'suggested' and action == 'fetch', '--probes suggested requires run or agent'),
            (probes == 'recorded' and self.suite != 'swe', 'recorded trajectories exist only for the original suite'),
            (
                self.suite == 'qa' and action == 'run' and (self.lines is not None or self.context_lines is not None),
                'Q&A provides file references only, without edit locations',
            ),
            (self.suite == 'qa' and self.sample == 'remaining', 'Q&A always uses every eligible question'),
        ]
        for broken, message in rules:
            if broken:
                raise ValueError(message)
        return self

    def config(self) -> RunConfig:
        if self.action not in ('run', 'agent'):
            raise ValueError('only run and agent score tasks')
        if self.output is None:
            raise ValueError('--output is required for run and agent')
        lines = self.lines
        if self.action == 'agent' and lines is None and self.context_lines is None:
            lines = 21
        return RunConfig(
            cache=self.cache,
            binary=self.binary,
            output=self.output,
            split=self.split,
            action=self.action,
            algo=self.algo,
            lines=lines,
            context_lines=self.context_lines,
            probes=self.probes,
            transport=self.transport,
            timeout=self.timeout,
            resume=self.resume,
            transient=self.transient,
            formats=self.formats,
            reference=self.reference,
        )


def select_tasks(args: Args) -> list[Task]:
    selected = [
        case
        for case in cases(args.cache, args.action == 'fetch', args.sample, args.suite)
        if split(case.repo) == args.split and (not args.repo or case.repo in args.repo)
    ]
    if args.suite == 'qa' and args.action != 'fetch':
        selected = questions(selected, lambda repo: git_dir(args.cache, repo))
    return trajectories.recorded_tasks(selected) if args.probes == 'recorded' else selected


def fetch(args: Args, selected: list[Task]) -> None:
    failed: list[str] = []
    for repo, group in itertools.groupby(selected, key=lambda row: row.repo):
        try:
            fetch_bases(args.cache, repo, group)
        except subprocess.CalledProcessError:
            failed.append(repo)
    if failed:
        fail(f'failed to fetch {failed}')
    if args.probes == 'recorded':
        for task in selected:
            trajectories.checked(args.cache, task.id, fetch=True)


def main(
    ctx: typer.Context,
    action: Annotated[Action, typer.Argument(help='fetch inputs, list or prepare tasks, or score them')],
    split_: Annotated[Split, typer.Option('--split', help='repository split')],
    cache: Annotated[Path, typer.Option(help='datasets, repositories and prepared trees')] = Path('target/swe'),
    suite: Annotated[Suite, typer.Option(help='original issues, additional fix tasks, or repository Q&A')] = 'swe',
    sample: Annotated[
        SampleMode, typer.Option(help='use capped issues per repo, the disjoint remainder, or their union')
    ] = 'balanced',
    repo: Annotated[list[str] | None, typer.Option(help='keep only this repository, repeatable')] = None,
    binary: Annotated[Path, typer.Option(help='rr executable to score')] = BINARY,
    algo: Annotated[str | None, typer.Option(help='ranking algorithm passed to rr')] = None,
    output: Annotated[Path | None, typer.Option(help='JSONL rows for run and agent')] = None,
    resume: Annotated[bool, typer.Option('--resume', help='append to an output made with the same settings')] = False,
    formats: Annotated[
        bool, typer.Option('--formats', help='also search five presentations of each issue in the same index')
    ] = False,
    transient: Annotated[
        bool,
        typer.Option(
            '--transient', help='materialize missing pre-fix trees one at a time and release them after scoring'
        ),
    ] = False,
    reference: Annotated[
        tuple[Path, Path] | None,
        typer.Option(metavar='BINARY OUTPUT', help='also run a default file-only reference against the same input'),
    ] = None,
    probes: Annotated[
        Strategy, typer.Option(help='fixed issue-only literals, archived searches or CLI suggestions')
    ] = 'fixed',
    transport: Annotated[
        Transport, typer.Option(help='rank matching lines and context or whole files from rg -l -0')
    ] = 'lines',
    timeout: Annotated[int, typer.Option(help='seconds allowed for each search process')] = 240,
    lines: Annotated[
        int | None, typer.Option(min=1, help='measure predicted ranges at this per-file line budget')
    ] = None,
    context_lines: Annotated[
        int | None, typer.Option(min=1, help='measure ranges sharing this many lines per query')
    ] = None,
) -> None:
    try:
        args = Args(
            action=action,
            cache=cache,
            split=split_,
            suite=suite,
            sample=sample,
            repo=repo or [],
            binary=binary,
            algo=algo,
            output=output,
            resume=resume,
            formats=formats,
            transient=transient,
            reference=reference,
            probes=probes,
            transport=transport,
            timeout=timeout,
            lines=lines,
            context_lines=context_lines,
        )
        config = args.config() if args.action in ('run', 'agent') else None
    except ValidationError as error:
        ctx.fail('; '.join(str(e['ctx']['error']) if 'ctx' in e else e['msg'] for e in error.errors()))
    except ValueError as error:
        ctx.fail(str(error))
    args.cache.mkdir(exist_ok=True, parents=True)
    selected = select_tasks(args)
    if not selected:
        ctx.fail('no tasks selected')
    match args.action:
        case 'fetch':
            fetch(args, selected)
        case 'prepare':
            for case in selected:
                prepare(args.cache, case)
        case 'list':
            for case in selected:
                out.print(case.dataset, case.repo, case.id, case.base)
        case 'run' | 'agent':
            assert config is not None
            run(config, selected)
        case _:
            assert_never(args.action)


app = command(main, __doc__)

if __name__ == '__main__':
    app(prog_name='uv run --locked -m benchmarks.issues')
