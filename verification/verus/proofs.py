"""Check the kernel proofs with a pinned Verus, installing it if it is missing."""
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

VERSION = '0.2026.12.20.7c69201'
TOOLCHAIN = '1.100.1'
# Release platform and archive SHA-256 for each supported host.
BUILDS = {
    ('Darwin', 'arm64'): ('arm64-macos', '2b4d17369c8e8e19d20455cda8ac057685c0f0735483ea964f99f4c7ba56627c'),
    ('Linux', 'x86_64'): ('x86-linux', 'eadaef1792343e7bb8c220d63411d228d898085f5a66bca79e15754cf443b365'),
}
KERNELS = ('plan', 'position', 'search', 'text')
ROOT = Path(__file__).resolve().parents[2]


def check_sha256(path: Path, expected: str) -> None:
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f'error: sha256 mismatch for {path.name}: expected {expected}, got {actual}')


def install() -> Path:
    """Return the pinned Verus binary, downloading it and its Rust toolchain if needed."""
    host = (platform.system(), platform.machine())
    if host not in BUILDS:
        raise SystemExit(f'error: no pinned Verus build for {" ".join(host)}')
    name, sha256 = BUILDS[host]
    directory = ROOT / '.tools' / f'verus-{VERSION}'
    release = directory / f'verus-{name}'
    if not os.access(release / 'verus', os.X_OK):
        print(f'installing Verus {VERSION} into {directory}', file=sys.stderr)
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='download.', dir=directory) as download:
            archive = Path(download, f'verus-{VERSION}-{name}.zip')
            url = f'https://github.com/verus-lang/verus/releases/download/release/{VERSION}/{archive.name}'
            subprocess.run(['curl', '--fail', '--silent', '--show-error', '--location', '--retry', '3',
                            '--output', archive, url], check=True)
            check_sha256(archive, sha256)
            # Unlike zipfile, unzip keeps the executable bits.
            subprocess.run(['unzip', '-q', archive, '-d', download], check=True)
            shutil.rmtree(release, ignore_errors=True)
            Path(download, release.name).rename(release)
    if subprocess.run(['rustup', 'run', TOOLCHAIN, 'rustc', '--version'],
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0:
        subprocess.run(['rustup', 'toolchain', 'install', TOOLCHAIN, '--profile', 'minimal', '--no-self-update'],
                       check=True)
    return release / 'verus'


def kernel_source(kernel: str) -> Path:
    return ROOT / 'crates' / f'{kernel}-kernel' / 'src'


def command(verus: Path, kernel: str, source: Path) -> list[str]:
    # --no-cheating rejects assume, admit, external_body and axioms.
    # --no-external-by-default checks every function, annotated or not.
    return [str(verus), str(source / 'lib.rs'), '--crate-type', 'lib', '--crate-name', f'repo_reaper_{kernel}_kernel',
            '--edition', '2024', '--no-cheating', '--no-external-by-default',
            '--num-threads', os.environ.get('VERUS_THREADS', '3')]


def check() -> Path:
    """Verify every kernel, then return the Verus binary."""
    verus = install()
    for kernel in KERNELS:
        if subprocess.run(command(verus, kernel, kernel_source(kernel))).returncode != 0:
            raise SystemExit(f'error: the {kernel} kernel does not verify')
    return verus


if __name__ == '__main__':
    check()
