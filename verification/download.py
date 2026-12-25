"""Stage a pinned tool archive beside its installation directory."""

import hashlib
import subprocess
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def verified_archive(url: str, expected: str, directory: Path) -> Generator[Path]:
    """Allow extraction only after the complete download matches its SHA-256."""
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='download.', dir=directory) as work:
        archive = Path(work, 'archive')
        try:
            subprocess.run(
                ['curl', '--fail', '--silent', '--show-error', '--location', '--retry', '3', '--output', archive, url],
                check=True,
            )
        except subprocess.CalledProcessError as error:
            raise SystemExit(f'error: curl exited with status {error.returncode} for {url}') from error

        digest = hashlib.sha256()
        with archive.open('rb') as source:
            while block := source.read(1 << 20):
                digest.update(block)
        actual = digest.hexdigest()
        if actual != expected:
            raise SystemExit(f'error: sha256 mismatch for {url}: expected {expected}, got {actual}')
        yield archive
