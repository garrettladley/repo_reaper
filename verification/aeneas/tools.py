"""Pinned verification tools and the steps that proofs.py and mutants.py share."""

import os
import platform
import re
import shlex
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple, NoReturn

from verification.download import verified_archive

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TOOLS = REPO / '.tools'

# The release suffix identifies the Lean backend in lakefile.toml.
# Bundled Charon's rust-toolchain file specifies the Rust nightly.
AENEAS_RELEASE = 'nightly-2026.12.23-6aaefc2'
RUST_NIGHTLY = 'nightly-2026-11-25'
ELAN_RELEASE = 'v4.5.0'

AENEAS = TOOLS / f'aeneas-{AENEAS_RELEASE}'
ELAN = TOOLS / 'elan'

Command = Sequence[str | Path]


class Asset(NamedTuple):
    name: str
    sha256: str


class Assets(NamedTuple):
    aeneas: Asset
    elan: Asset


ASSETS = {
    ('Darwin', 'arm64'): Assets(
        Asset('aeneas-macos-aarch64.tar.gz', '9d3c748f3ced12a468cac58221611346c91f437c9c243be039d177ca45a45f12'),
        Asset('elan-aarch64-apple-darwin.tar.gz', '168e74a381e01c4d6d322f04dc72ab08fec416cbfb3aaa7805f209231f61acf6'),
    ),
    ('Linux', 'x86_64'): Assets(
        Asset('aeneas-linux-x86_64.tar.gz', 'cbbae7f09a6f5d4c32faf0f6a6ab62ab0b249f576a09bab44f4c0368f964b2dc'),
        Asset(
            'elan-x86_64-unknown-linux-gnu.tar.gz', '797beeb1244d07a6887942f85b32b5c03339c5a69adbb24ffa6ca747eb6bd5e4'
        ),
    ),
}


def tool_environment(base: Mapping[str, str]) -> dict[str, str]:
    # Aeneas's lakefile reads CI and would recompile its whole library.
    env = {key: value for key, value in base.items() if key != 'CI'}
    env.update(
        ELAN_HOME=str(ELAN),
        MATHLIB_CACHE_DIR=str(TOOLS / 'mathlib-cache'),
        PATH=os.pathsep.join([str(ELAN / 'bin'), base.get('PATH', os.defpath)]),
    )
    return env


def step(message: str) -> None:
    print(f'\n==> {message}', flush=True)


def fail(message: str) -> NoReturn:
    raise SystemExit(f'error: {message}')


def attempt(
    command: Command, cwd: Path = REPO, *, echo: bool = False, env: Mapping[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Run a command and collect stdout and stderr together. With echo, also print them as they arrive."""
    environment = tool_environment(os.environ)
    if env is not None:
        environment.update(env)
    lines = []
    with subprocess.Popen(
        command,
        cwd=cwd,
        env=environment,
        encoding='utf-8',
        errors='replace',
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ) as process:
        assert process.stdout is not None
        for line in process.stdout:
            lines.append(line)
            if echo:
                print(line, end='', flush=True)
    return subprocess.CompletedProcess(command, process.returncode, ''.join(lines))


def run(command: Command, cwd: Path = REPO, *, echo: bool = True, env: Mapping[str, str] | None = None) -> str:
    """Return the output of a command that must succeed. Without echo, it is printed only on failure."""
    result = attempt(command, cwd, echo=echo, env=env)
    if result.returncode != 0:
        if not echo:
            print(result.stdout, flush=True)
        fail(f'{shlex.join(map(str, command))} exited with status {result.returncode}')
    return result.stdout


def fetch(url: str, sha256: str, dest: Path) -> None:
    """Replace dest with the contents of a tarball, once its checksum matches."""
    with verified_archive(url, sha256, dest.parent) as archive:
        unpacked = archive.parent / 'unpacked'
        unpacked.mkdir()
        run(['tar', '-xzf', archive, '-C', unpacked])
        if dest.exists():
            shutil.rmtree(dest)
        unpacked.rename(dest)


def install_tools() -> None:
    host = platform.system(), platform.machine()
    if host not in ASSETS:
        fail(f'unsupported platform: {" ".join(host)}')
    assets = ASSETS[host]
    if not AENEAS.is_dir():
        step(f'installing Aeneas {AENEAS_RELEASE}')
        fetch(
            f'https://github.com/AeneasVerif/aeneas/releases/download/{AENEAS_RELEASE}/{assets.aeneas.name}',
            assets.aeneas.sha256,
            AENEAS,
        )
    if not os.access(ELAN / 'bin/lake', os.X_OK):
        step(f'installing elan {ELAN_RELEASE}')
        installer = TOOLS / 'elan-init'
        fetch(
            f'https://github.com/leanprover/elan/releases/download/{ELAN_RELEASE}/{assets.elan.name}',
            assets.elan.sha256,
            installer,
        )
        run([installer / 'elan-init', '-y', '--no-modify-path', '--default-toolchain', 'none'])
    installed = attempt(['rustup', 'component', 'list', '--installed', '--toolchain', RUST_NIGHTLY])
    if installed.returncode != 0 or not re.search('^rustc-dev', installed.stdout, re.MULTILINE):
        step(f'installing {RUST_NIGHTLY} for Charon')
        run(
            [
                'rustup',
                'toolchain',
                'install',
                RUST_NIGHTLY,
                '--profile',
                'minimal',
                '--component',
                'rustc-dev,llvm-tools,rust-src,miri',
            ]
        )


def extract(workspace: Path, out: Path, *cargo_args: str, echo: bool = True) -> str:
    """Translate the kernel in a Cargo workspace to Lean."""
    llbc = out / 'Generated.llbc'
    # Charon needs a real compile, so use a fresh target directory.
    run(
        [
            AENEAS / 'charon',
            'cargo',
            '--preset=aeneas',
            '--dest-file',
            llbc,
            '--',
            '--package',
            'repo-reaper-postings-kernel',
            *cargo_args,
        ],
        workspace,
        echo=echo,
        env={'CARGO_TARGET_DIR': str(out / 'target')},
    )
    run(
        [AENEAS / 'aeneas', '-no-progress-bar', '-warnings-as-errors', '-backend', 'lean', '-dest', out, llbc],
        echo=echo,
    )
    generated = out / 'Generated.lean'
    if not generated.is_file():
        fail('Aeneas produced no Generated.lean')
    return generated.read_text(encoding='utf-8')


def mathlib_imports(source: str) -> set[str]:
    return set(re.findall(r'^(?:public )?(?:meta )?import (?:all )?(Mathlib[.A-Za-z0-9_]*)', source, re.MULTILINE))


def prepare_lake() -> None:
    """Fetch compiled Lean dependencies."""
    lean = AENEAS / 'backends/lean'
    # Only the Mathlib modules Aeneas imports.
    modules = {
        module
        for library in ('Aeneas', 'AeneasMeta')
        for path in (lean / library).rglob('*.lean')
        for module in mathlib_imports(path.read_text(encoding='utf-8'))
    }
    run(['lake', 'exe', 'cache', 'get', *sorted(modules)], HERE, echo=False)
    # Lake would otherwise download this build without checking its hash.
    package = HERE / '.lake/packages/aeneas/backends/lean/.lake'
    release = package / 'release'
    if not release.is_file() or release.read_text().strip() != AENEAS_RELEASE:
        shutil.rmtree(package, ignore_errors=True)
        shutil.copytree(lean / '.lake/build', package / 'build', symlinks=True)
        release.write_text(f'{AENEAS_RELEASE}\n')


def lake_build(project: Path, *targets: str, echo: bool = False) -> subprocess.CompletedProcess[str]:
    return attempt(['lake', 'build', '--wfail', *targets], project, echo=echo, env={'LAKE_NO_CACHE': '1'})
