#!/usr/bin/env python3
"""Build paired release binaries. Train on a separate, deterministic synthetic tree."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from repeat import patterns

TRAIN_SEED = 0xCAFEF00D
CHECK_SEED = 0x5EEDCAFE


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(items):
    return b''.join((json.dumps(q) + '\n').encode() for q in items)


def requests(fixture, index):
    """Return workload arguments, input bytes and expected JSON response counts."""
    examples = fixture['examples']
    queries = [row['query'] for row in examples]
    regexes = patterns(examples)
    needle = regexes[0]
    issue = f'Unexpected status from `{needle}`\nRetry after a failed job returns an old status.'
    snapshot = ['--index-dir', index]
    yield 'identifier', ['--json', queries[0]], b'', 1
    yield 'common', ['--json', '--files', 'order status job'], b'', 1
    yield 'issue', ['--json', '--context-lines', '210', issue], b'', 1
    yield 'explain', ['--json', '--explain', queries[2]], b'', 1
    yield 'suggest', ['--json', '--suggest', '-n3', issue], b'', 1
    yield 'ranked', ['--batch'], encoded(queries), len(queries)
    yield 'build', [*snapshot, '--reindex', '--json', queries[0]], b'', 1
    yield 'validate', [*snapshot, '--json', queries[0]], b'', 1
    frozen = queries[:12]
    yield 'frozen', [*snapshot, '--frozen-index', '--batch'], encoded(frozen), len(frozen)
    yield 'regex', ['regex', '--json', needle], b'', 1
    yield 'regex-batch', ['regex', '--batch'], encoded(regexes), len(regexes)
    probe = ['rg', '--no-config', '--no-ignore', '--threads=1', '-F', '-e', 'status']
    for name, flags, mode in [('paths', ['-l', '-0'], '--paths0'), ('matches', ['--json', '-C', '2'], '--stdin')]:
        data = subprocess.check_output([*probe, *flags, '.'], cwd=fixture['local_root'])
        yield name, [mode, '--json', 'order status job'], data, 1


def exercise(binary, fixture, cache, env):
    binary, cache = binary.resolve(), cache.resolve()
    results, replies = {}, {}
    for name, args, data, count in requests(fixture, cache):
        proc = subprocess.run([binary, *args], input=data, cwd=fixture['local_root'],
                              env=env, stdout=subprocess.PIPE, check=True, timeout=180)
        responses = proc.stdout.splitlines()
        if not count or len(responses) != count or not all(
                isinstance(items := json.loads(row), list) and items for row in responses):
            raise ValueError(f'invalid response to {name}')
        results[name] = sha(proc.stdout)
        replies[name] = [sha(row) for row in responses]
    validate(replies)
    return results


def validate(replies):
    for name in ('identifier', 'build', 'validate', 'frozen'):
        if replies[name] != replies['ranked'][:len(replies[name])]:
            raise ValueError(f'{name} differs from ranked batch')
    if replies['regex'] != replies['regex-batch'][:1]:
        raise ValueError('single regex differs from regex batch')


def compile_stage(name, work, build_dir, host, flags, env, minimal):
    print(f'Building {name}', flush=True)
    start = time.monotonic()
    args = ['cargo', 'build', '--locked', '--release', '--target', host,
            '--target-dir', build_dir, '-p', 'repo-reaper-cli', '--bin', 'rr']
    if name == 'release':
        args += ['-p', 'repo-reaper-workload', '--bin', 'repo-reaper-workload']
    if minimal:
        args.append('--no-default-features')
    subprocess.run(args, env={**env, 'CARGO_ENCODED_RUSTFLAGS': '\x1f'.join(flags)}, check=True)
    binary = work / f'rr-{name}'
    shutil.copy2(build_dir / host / 'release' / 'rr', binary)
    return binary, dict(seconds=time.monotonic() - start, bytes=binary.stat().st_size,
                        sha256=sha(binary.read_bytes()), rustflags=flags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path, help='new directory for binaries, trees and profile data')
    parser.add_argument('--build-dir', type=Path, default=Path('target/pgo-build'))
    parser.add_argument('--profdata', type=Path, help='path to the matching llvm-profdata executable')
    parser.add_argument('--scale', choices=['small', 'medium', 'large'], default='medium')
    parser.add_argument('--minimal', action='store_true', help='compile both CLI builds without default features')
    args = parser.parse_args()
    work = args.work.resolve()
    build_dir = args.build_dir.resolve()
    host = subprocess.check_output(['rustc', '--print', 'host-tuple'], text=True).strip()
    libdir = Path(subprocess.check_output(['rustc', '--print', 'target-libdir'], text=True).strip())
    tool = (args.profdata or libdir.parent / 'bin' / 'llvm-profdata').resolve()
    if not tool.is_file():
        parser.error('install the llvm-tools-preview rustup component or supply --profdata')
    if os.environ.get('RUSTFLAGS') or os.environ.get('CARGO_ENCODED_RUSTFLAGS'):
        parser.error('unset custom compiler flags before comparing the paired builds')
    env = dict(os.environ)
    env.setdefault('CARGO_BUILD_JOBS', '2')
    env.setdefault('RAYON_NUM_THREADS', '2')
    env.pop('RR_TRACE', None)
    env.pop('LLVM_PROFILE_FILE', None)
    report = dict(rustc=subprocess.check_output(['rustc', '-vV'], text=True),
                  llvm=subprocess.check_output([tool, '--version'], text=True),
                  host=host, minimal=args.minimal, scale=args.scale, train_seed=TRAIN_SEED,
                  check_seed=CHECK_SEED, workers=env['RAYON_NUM_THREADS'],
                  jobs=env['CARGO_BUILD_JOBS'])
    work.mkdir(parents=True)
    raw = work / 'raw'
    raw.mkdir()
    profile = work / 'merged.profdata'

    def build(stage, *flags):
        binary, report[stage] = compile_stage(stage, work, build_dir, host, list(flags), env, args.minimal)
        return binary

    def generate(name, scale, seed):
        directory = work / name
        generator = build_dir / host / 'release' / 'repo-reaper-workload'
        subprocess.run([generator, directory, scale, str(seed)], check=True, env=env)
        return json.loads((directory / 'eval.json').read_bytes())

    reference = build('release')
    train = generate('train', args.scale, TRAIN_SEED)
    check = generate('check', 'small', CHECK_SEED)
    instrumented = build('instrumented', f'-Cprofile-generate={raw}')
    report['training'] = exercise(instrumented, train, work / 'index-train',
                                  {**env, 'LLVM_PROFILE_FILE': str(raw / '%m.profraw')})
    if not list(raw.glob('*.profraw')):
        raise ValueError('instrumentation produced no profile')
    subprocess.run([tool, 'merge', '--failure-mode=any', '--num-threads=2', '-o', profile, raw], check=True)
    report['profile'] = subprocess.check_output([tool, 'show', profile], text=True)
    # Cargo tracks the flag, so include the contents even if a work path is reused.
    report['profile_sha256'] = sha(profile.read_bytes())
    profile = profile.rename(work / f"merged-{report['profile_sha256']}.profdata")
    optimized = build('pgo', f'-Cprofile-use={profile}')
    expected = exercise(reference, check, work / 'index-ref', env)
    actual = exercise(optimized, check, work / 'index-pgo', env)
    if actual != expected:
        raise ValueError(f'changed responses in {[k for k in actual if actual[k] != expected[k]]}')
    report['checked'] = actual
    (work / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Checked {len(actual)} workloads. Compare {reference} and {optimized}.')


if __name__ == '__main__':
    main()
