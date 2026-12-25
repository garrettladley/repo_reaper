"""Build paired release binaries. Train on a separate, deterministic synthetic tree."""

import argparse
import json
import os
import shutil
import subprocess
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from benchmarks.common.data import encode_jsonl, file_sha256, parse_json, sha256
from benchmarks.generated.fixture import Fixture, load_fixture, patterns

TRAIN_SEED = 0xCAFEF00D
CHECK_SEED = 0x5EEDCAFE
Replies = dict[str, list[str]]


class Request(NamedTuple):
    """Workload arguments, input bytes and the expected number of JSON responses."""

    name: str
    args: list[str]
    data: bytes = b''
    responses: int = 1


class Args(argparse.Namespace):
    work: Path
    build_dir: Path
    profdata: Path | None
    scale: str
    minimal: bool


def requests(fixture: Fixture, index: Path) -> Iterator[Request]:
    examples = fixture['examples']
    queries = [row['query'] for row in examples]
    regexes = patterns(examples)
    needle = regexes[0]
    issue = f'Unexpected status from `{needle}`\nRetry after a failed job returns an old status.'
    snapshot = ['--index-dir', str(index)]
    yield Request('identifier', ['--json', queries[0]])
    yield Request('common', ['--json', '--files', 'order status job'])
    yield Request('issue', ['--json', '--context-lines', '210', issue])
    yield Request('explain', ['--json', '--explain', queries[2]])
    yield Request('suggest', ['--json', '--suggest', '-n3', issue])
    yield Request('ranked', ['--batch'], encode_jsonl(queries), len(queries))
    yield Request('build', [*snapshot, '--reindex', '--json', queries[0]])
    yield Request('validate', [*snapshot, '--json', queries[0]])
    frozen = queries[:12]
    yield Request('frozen', [*snapshot, '--frozen-index', '--batch'], encode_jsonl(frozen), len(frozen))
    yield Request('regex', ['regex', '--json', needle])
    yield Request('regex-batch', ['regex', '--batch'], encode_jsonl(regexes), len(regexes))
    probe = ['rg', '--no-config', '--no-ignore', '--threads=1', '-F', '-e', 'status']
    for name, flags, mode in [('paths', ['-l', '-0'], '--paths0'), ('matches', ['--json', '-C', '2'], '--stdin')]:
        data = subprocess.check_output([*probe, *flags, '.'], cwd=fixture['local_root'])
        yield Request(name, [mode, '--json', 'order status job'], data)


def exercise(binary: Path, fixture: Fixture, cache: Path, env: Mapping[str, str]) -> dict[str, str]:
    """Run every workload and return a digest of each output."""
    binary, cache = binary.resolve(), cache.resolve()
    results: dict[str, str] = {}
    replies: Replies = {}
    for name, args, data, expected in requests(fixture, cache):
        proc = subprocess.run(
            [str(binary), *args],
            input=data,
            cwd=fixture['local_root'],
            env=env,
            stdout=subprocess.PIPE,
            check=True,
            timeout=180,
        )
        responses = proc.stdout.splitlines()
        if len(responses) != expected or not all(parse_json(list[object], row) for row in responses):
            raise ValueError(f'invalid response to {name}')
        results[name] = sha256(proc.stdout)
        replies[name] = [sha256(row) for row in responses]
    validate(replies)
    return results


def validate(replies: Replies) -> None:
    for name in ('identifier', 'build', 'validate', 'frozen'):
        if replies[name] != replies['ranked'][: len(replies[name])]:
            raise ValueError(f'{name} differs from ranked batch')
    if replies['regex'] != replies['regex-batch'][:1]:
        raise ValueError('single regex differs from regex batch')


class Builder:
    """Compile the CLI into a shared target directory and record each stage in a report."""

    def __init__(self, args: Args, env: dict[str, str], report: dict[str, object]) -> None:
        self.work = args.work.resolve()
        self.minimal = args.minimal
        self.build_dir = args.build_dir.resolve()
        self.host = subprocess.check_output(['rustc', '--print', 'host-tuple'], text=True).strip()
        self.env = env
        self.report = report

    def build(self, name: str, flags: Sequence[str] = ()) -> Path:
        print(f'Building {name}', flush=True)
        start = time.monotonic()
        command = [
            'cargo',
            'build',
            '--locked',
            '--release',
            '--target',
            self.host,
            '--target-dir',
            str(self.build_dir),
            '-p',
            'repo-reaper-cli',
            '--bin',
            'rr',
        ]
        if name == 'release':
            command += ['-p', 'repo-reaper-workload', '--bin', 'repo-reaper-workload']
        if self.minimal:
            command.append('--no-default-features')
        subprocess.run(command, env={**self.env, 'CARGO_ENCODED_RUSTFLAGS': '\x1f'.join(flags)}, check=True)
        binary = self.work / f'rr-{name}'
        shutil.copy2(self.build_dir / self.host / 'release' / 'rr', binary)
        self.report[name] = {
            'seconds': time.monotonic() - start,
            'bytes': binary.stat().st_size,
            'sha256': file_sha256(binary),
            'rustflags': list(flags),
        }
        return binary

    def generate(self, name: str, scale: str, seed: int) -> Fixture:
        directory = self.work / name
        generator = self.build_dir / self.host / 'release' / 'repo-reaper-workload'
        subprocess.run([generator, directory, scale, str(seed)], check=True, env=self.env)
        return load_fixture(directory / 'eval.json')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path, help='new directory for binaries, trees and profile data')
    parser.add_argument('--build-dir', type=Path, default=Path('target/pgo-build'))
    parser.add_argument('--profdata', type=Path, help='path to the matching llvm-profdata executable')
    parser.add_argument('--scale', choices=['small', 'medium', 'large'], default='medium')
    parser.add_argument('--minimal', action='store_true', help='compile both CLI builds without default features')
    args = parser.parse_args(namespace=Args())
    libdir = Path(subprocess.check_output(['rustc', '--print', 'target-libdir'], text=True).strip())
    tool = (args.profdata or libdir.parent / 'bin' / 'llvm-profdata').resolve()
    if not tool.is_file():
        parser.error('install the llvm-tools-preview rustup component or supply --profdata')
    if os.environ.get('RUSTFLAGS', '') or os.environ.get('CARGO_ENCODED_RUSTFLAGS', ''):
        parser.error('unset custom compiler flags before comparing the paired builds')
    env = {'CARGO_BUILD_JOBS': '2', 'RAYON_NUM_THREADS': '2', **os.environ}
    env.pop('RR_TRACE', None)
    env.pop('LLVM_PROFILE_FILE', None)
    report: dict[str, object] = {}
    builder = Builder(args, env, report)
    report.update(
        rustc=subprocess.check_output(['rustc', '-vV'], text=True),
        llvm=subprocess.check_output([tool, '--version'], text=True),
        host=builder.host,
        minimal=args.minimal,
        scale=args.scale,
        train_seed=TRAIN_SEED,
        check_seed=CHECK_SEED,
        workers=env['RAYON_NUM_THREADS'],
        jobs=env['CARGO_BUILD_JOBS'],
    )
    work = builder.work
    work.mkdir(parents=True)
    raw = work / 'raw'
    raw.mkdir()

    reference = builder.build('release')
    train = builder.generate('train', args.scale, TRAIN_SEED)
    check = builder.generate('check', 'small', CHECK_SEED)
    instrumented = builder.build('instrumented', [f'-Cprofile-generate={raw}'])
    report['training'] = exercise(
        instrumented, train, work / 'index-train', {**env, 'LLVM_PROFILE_FILE': str(raw / '%m.profraw')}
    )
    if not list(raw.glob('*.profraw')):
        raise ValueError('instrumentation produced no profile')
    merged = work / 'merged.profdata'
    subprocess.run([tool, 'merge', '--failure-mode=any', '--num-threads=2', '-o', merged, raw], check=True)
    report['profile'] = subprocess.check_output([tool, 'show', merged], text=True)
    # Cargo tracks the flag, so include the contents even if a work path is reused.
    digest = report['profile_sha256'] = file_sha256(merged)
    profile = merged.rename(work / f'merged-{digest}.profdata')
    optimized = builder.build('pgo', [f'-Cprofile-use={profile}'])
    expected = exercise(reference, check, work / 'index-ref', env)
    actual = exercise(optimized, check, work / 'index-pgo', env)
    if actual != expected:
        raise ValueError(f'changed responses in {[k for k in actual if actual[k] != expected[k]]}')
    report['checked'] = actual
    (work / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Checked {len(actual)} workloads. Compare {reference} and {optimized}.')


if __name__ == '__main__':
    main()
