"""Check the crates/postings-kernel proofs."""

import argparse
import difflib
import tempfile
from pathlib import Path

from verification.aeneas.tools import HERE, REPO, extract, fail, install_tools, lake_build, prepare_lake, step

GENERATED = HERE / 'PostingsKernel/Generated.lean'
THEOREMS = 'intersect_spec', 'union_spec'


class Args(argparse.Namespace):
    update: bool


def stale_diff(checked_in: str, generated: str) -> str:
    return ''.join(
        difflib.unified_diff(
            checked_in.splitlines(keepends=True),
            generated.splitlines(keepends=True),
            'PostingsKernel/Generated.lean',
            'regenerated',
        )
    )


def missing_axiom_reports(log: str) -> list[str]:
    """Theorems that the build did not report as using only Lean's standard axioms."""
    return [
        theorem
        for theorem in THEOREMS
        if f"'repo_reaper_postings_kernel.{theorem}' depends on axioms: "
        '[propext, Classical.choice, Quot.sound]' not in log
    ]


def main() -> None:
    parser = argparse.ArgumentParser(prog='just aeneas proofs', description=__doc__)
    parser.add_argument('--update', action='store_true', help='regenerate the Lean first')
    args = parser.parse_args(namespace=Args())
    install_tools()

    step('translating crates/postings-kernel to Lean')
    with tempfile.TemporaryDirectory() as work:
        generated = extract(REPO, Path(work), '--locked')
    if args.update:
        GENERATED.write_text(generated, encoding='utf-8')
    elif diff := stale_diff(GENERATED.read_text(encoding='utf-8'), generated):
        print(diff, flush=True)
        fail('PostingsKernel/Generated.lean is stale: run just aeneas proofs --update and repair the proofs')

    step('fetching Lean dependencies')
    prepare_lake()

    step('checking the proofs')
    build = lake_build(HERE, echo=True)
    if build.returncode != 0:
        fail('the proofs do not check')
    if missing := missing_axiom_reports(build.stdout):
        fail(f'no axiom report for {", ".join(missing)}')


if __name__ == '__main__':
    main()
