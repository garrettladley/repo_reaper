"""Stage a pinned tool archive beside its installation directory."""
from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


@contextmanager
def verified_archive(url: str, expected: str, directory: Path) -> Iterator[Path]:
    """Allow extraction only after the complete download matches its SHA-256."""
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='download.', dir=directory) as work:
        archive = Path(work, 'archive')
        try:
            subprocess.run(['curl', '--fail', '--silent', '--show-error', '--location', '--retry', '3',
                            '--output', archive, url], check=True)
        except subprocess.CalledProcessError as error:
            raise SystemExit(f'error: curl exited with status {error.returncode} for {url}')

        digest = hashlib.sha256()
        with archive.open('rb') as source:
            while block := source.read(1 << 20):
                digest.update(block)
        actual = digest.hexdigest()
        if actual != expected:
            raise SystemExit(f'error: sha256 mismatch for {url}: expected {expected}, got {actual}')
        yield archive
