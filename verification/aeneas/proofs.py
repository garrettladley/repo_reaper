"""Check the crates/postings-kernel proofs."""

import difflib
import tempfile
from pathlib import Path
from typing import Annotated

import typer

from verification.aeneas.tools import HERE, REPO, extract, install_tools, lake_build, prepare_lake
from verification.cli import command, fail, step

GENERATED = HERE / 'PostingsKernel/Generated.lean'
THEOREMS = 'intersect_spec', 'union_spec'


def stale_diff(checked_in: str, generated: str) -> str:
    return ''.join(
        difflib.unified_diff(
            checked_in.splitlines(keepends=True),
            generated.splitlines(keepends=True),
            'PostingsKernel/Generated.lean',
            'regenerated',
        )
    )


def require_fresh(generated: str) -> None:
    if diff := stale_diff(GENERATED.read_text(encoding='utf-8'), generated):
        print(diff, flush=True)
        fail('PostingsKernel/Generated.lean is stale: run just aeneas proofs --update and repair the proofs')


def missing_axiom_reports(log: str) -> list[str]:
    """Theorems that the build did not report as using only Lean's standard axioms."""
    return [
        theorem
        for theorem in THEOREMS
        if f"'repo_reaper_postings_kernel.{theorem}' depends on axioms: "
        '[propext, Classical.choice, Quot.sound]' not in log
    ]


def main(update: Annotated[bool, typer.Option('--update', help='regenerate the Lean first')] = False) -> None:
    install_tools()

    step('translating crates/postings-kernel to Lean')
    with tempfile.TemporaryDirectory() as work:
        generated = extract(REPO, Path(work), '--locked')
    if update:
        GENERATED.write_text(generated, encoding='utf-8')
    else:
        require_fresh(generated)

    step('fetching Lean dependencies')
    prepare_lake()

    step('checking the proofs')
    build = lake_build(HERE, echo=True)
    if build.returncode != 0:
        fail('the proofs do not check')
    if missing := missing_axiom_reports(build.stdout):
        fail(f'no axiom report for {", ".join(missing)}')


app = command(main, __doc__)

if __name__ == '__main__':
    app(prog_name='just aeneas proofs')
