"""Local issue-to-code retrieval. No builds, installs or tests in the target repositories."""

import argparse
import itertools
import subprocess
from pathlib import Path
from typing import Literal

from benchmarks.common.cli import BINARY, positive
from benchmarks.issues import trajectories
from benchmarks.issues.corpus import fetch_bases, git_dir, prepare
from benchmarks.issues.datasets import cases
from benchmarks.issues.models import RunConfig, SampleMode, Split, Strategy, Suite, Task, Transport
from benchmarks.issues.runner import run
from benchmarks.issues.sampling import questions, split


class Args(argparse.Namespace):
    action: Literal['fetch', 'list', 'prepare', 'run', 'agent']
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
    reference: list[Path] | None
    probes: Strategy
    transport: Transport
    timeout: int
    lines: int | None
    context_lines: int | None


def parse() -> tuple[argparse.ArgumentParser, Args]:
    parser = argparse.ArgumentParser(prog='uv run --locked -m benchmarks.issues', description=__doc__)
    parser.add_argument('action', choices=['fetch', 'list', 'prepare', 'run', 'agent'])
    parser.add_argument('--cache', type=Path, default=Path('target/swe'))
    parser.add_argument('--split', choices=['dev', 'test'], required=True)
    parser.add_argument(
        '--suite',
        choices=['swe', 'fixes', 'qa'],
        default='swe',
        help='original issues, additional fix tasks, or repository Q&A',
    )
    parser.add_argument(
        '--sample',
        choices=['balanced', 'remaining', 'all'],
        default='balanced',
        help='use capped issues per repo, the disjoint remainder, or their union',
    )
    parser.add_argument('--repo', action='append', default=[])
    parser.add_argument('--binary', type=Path, default=BINARY)
    parser.add_argument('--algo')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument(
        '--formats', action='store_true', help='also search five presentations of each issue in the same index'
    )
    parser.add_argument(
        '--transient',
        action='store_true',
        help='materialize missing pre-fix trees one at a time and release them after scoring',
    )
    parser.add_argument(
        '--reference',
        nargs=2,
        type=Path,
        metavar=('BINARY', 'OUTPUT'),
        help='also run a default file-only reference against the same input',
    )
    parser.add_argument(
        '--probes',
        choices=['fixed', 'recorded', 'suggested'],
        default='fixed',
        help='fixed issue-only literals, archived searches or CLI suggestions',
    )
    parser.add_argument(
        '--transport',
        choices=['lines', 'paths'],
        default='lines',
        help='rank matching lines and context or whole files from rg -l -0',
    )
    parser.add_argument('--timeout', type=int, default=240)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument('--lines', type=positive, help='measure predicted ranges at this per-file line budget')
    budget.add_argument('--context-lines', type=positive, help='measure ranges sharing this many lines per query')
    args = parser.parse_args(namespace=Args())
    if args.formats and (args.action != 'run' or args.probes != 'fixed'):
        parser.error('--formats requires run with fixed probes')
    if args.transient and args.action not in ('run', 'agent'):
        parser.error('--transient requires run or agent')
    if args.reference is not None and args.action != 'run':
        parser.error('--reference requires run')
    if args.transport != 'lines' and args.action != 'agent':
        parser.error('--transport paths requires agent')
    if args.probes != 'fixed' and args.action not in ('fetch', 'run', 'agent'):
        parser.error('--probes is only valid with fetch, run and agent')
    if args.probes == 'suggested' and args.action == 'fetch':
        parser.error('--probes suggested requires run or agent')
    if args.probes == 'recorded' and args.suite != 'swe':
        parser.error('recorded trajectories exist only for the original suite')
    if args.suite == 'qa':
        if args.action == 'run' and (args.lines is not None or args.context_lines is not None):
            parser.error('Q&A provides file references only, without edit locations')
        if args.sample == 'remaining':
            parser.error('Q&A always uses every eligible question')
    if args.action == 'agent' and args.lines is None and args.context_lines is None:
        args.lines = 21
    return parser, args


def select_tasks(args: Args) -> list[Task]:
    selected = [
        case
        for case in cases(args.cache, args.action == 'fetch', args.sample, args.suite)
        if split(case['repo']) == args.split and (not args.repo or case['repo'] in args.repo)
    ]
    if args.suite == 'qa' and args.action != 'fetch':
        selected = questions(selected, lambda repo: git_dir(args.cache, repo))
    return trajectories.recorded_tasks(selected) if args.probes == 'recorded' else selected


def fetch(args: Args, selected: list[Task]) -> None:
    failed = []
    for repo, group in itertools.groupby(selected, key=lambda row: row['repo']):
        try:
            fetch_bases(args.cache, repo, group)
        except subprocess.CalledProcessError:
            failed.append(repo)
    if failed:
        raise SystemExit(f'failed to fetch {failed}')
    if args.probes == 'recorded':
        for task in selected:
            trajectories.checked(args.cache, task['id'], fetch=True)


def main() -> None:
    parser, args = parse()
    args.cache.mkdir(exist_ok=True, parents=True)
    selected = select_tasks(args)
    if not selected:
        parser.error('no tasks selected')
    if args.action == 'fetch':
        fetch(args, selected)
    elif args.action == 'prepare':
        for case in selected:
            prepare(args.cache, case)
    elif args.action == 'list':
        for case in selected:
            print(case['dataset'], case['repo'], case['id'], case['base'])
    else:
        if not args.output:
            parser.error('--output is required for run and agent')
        reference = (args.reference[0], args.reference[1]) if args.reference is not None else None
        run(
            RunConfig(
                cache=args.cache,
                binary=args.binary,
                output=args.output,
                split=args.split,
                action=args.action,
                algo=args.algo,
                lines=args.lines,
                context_lines=args.context_lines,
                probes=args.probes,
                transport=args.transport,
                timeout=args.timeout,
                resume=args.resume,
                transient=args.transient,
                formats=args.formats,
                reference=reference,
            ),
            selected,
        )


if __name__ == '__main__':
    main()
