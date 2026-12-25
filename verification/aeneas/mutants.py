"""Check that broken variants of crates/postings-kernel fail the proofs."""

import difflib
import re
import shutil
import tempfile
from pathlib import Path
from typing import NamedTuple

from verification.aeneas.tools import HERE, REPO, attempt, extract, install_tools, lake_build, prepare_lake
from verification.cli import command, fail, step

KERNEL = Path('crates/postings-kernel')
LEAN_PROJECT = 'PostingsKernel.lean', 'lakefile.toml', 'lake-manifest.json', 'lean-toolchain'


class Mutant(NamedTuple):
    """Replacing before, which must occur exactly once, must break only the proof of theorem."""

    name: str
    theorem: str
    before: str
    after: str


MUTANTS = [
    # Keeps `j` in use so the generated signature does not change.
    Mutant(
        'union-drops-tail',
        'union_spec',
        """\
    append_from(&mut out, right, j);
""",
        """\
    if j > right.len() {
        append_from(&mut out, right, j);
    }
""",
    ),
    Mutant(
        'intersect-advances-wrong-side',
        'intersect_loop_spec',
        """\
        if l < r {
            i += 1;
""",
        """\
        if l < r {
            j += 1;
""",
    ),
    # The lines after the loop tell this apart from the same branch in `intersect`.
    Mutant(
        'union-repeats-shared-value',
        'union_loop_spec',
        """\
            i += 1;
            j += 1;
        }
    }
    append_from(&mut out, left, i);
""",
        """\
            i += 1;
        }
    }
    append_from(&mut out, left, i);
""",
    ),
    Mutant('append-reads-past-end', 'append_from_spec', 'while i < list.len()', 'while i <= list.len()'),
]


def mutate(source: str, mutant: Mutant) -> str:
    if (count := source.count(mutant.before)) != 1:
        raise ValueError(f'the text to replace occurs {count} times')
    return source.replace(mutant.before, mutant.after)


def failed_theorems(log: str, proofs: str) -> set[str]:
    """Theorems in Proofs.lean that a failed build rejected. Raises ValueError for any other error."""
    # A missing definition also fails inside the proofs, but tests none of them.
    if missing := re.search(r'^.*error.*unknown (?:identifier|constant).*', log, re.IGNORECASE | re.MULTILINE):
        raise ValueError(f'a definition went missing, so no proof was tested: {missing[0]}')
    failed: set[str] = set()
    for error in re.findall('^error: .*', log, re.MULTILINE):
        if at := re.match(r'error: PostingsKernel/Proofs\.lean:(\d+):', error):
            above = '\n'.join(proofs.splitlines()[: int(at[1])])
            theorems = [m[0].removeprefix('theorem ') for m in re.finditer(r'^theorem \S+', above, re.MULTILINE)]
            if not theorems:
                raise ValueError(f'failed before the first theorem: {error}')
            failed.add(theorems[-1])
            continue
        if error not in ('error: build failed', 'error: Lean exited with code 1'):
            raise ValueError(f'failed outside the proofs: {error}')
    return failed


def set_up(work: Path) -> None:
    """Copy the crate and the Lean project."""
    shutil.copytree(REPO / KERNEL, work / KERNEL)
    # The crate inherits its version, edition and license.
    package = re.search(r'^\[workspace\.package\]\n(?:.+\n)+', (REPO / 'Cargo.toml').read_text(), re.MULTILINE)
    if package is None:
        fail('Cargo.toml has no [workspace.package]')
    (work / 'Cargo.toml').write_text(
        f'[workspace]\nmembers = ["{KERNEL}"]\nresolver = "3"\n\n{package[0]}\n[workspace.lints.clippy]\n'
    )
    shutil.copytree(HERE / 'PostingsKernel', work / 'lean/PostingsKernel')
    for name in LEAN_PROJECT:
        shutil.copy2(HERE / name, work / 'lean')
    (work / 'lean/.lake').mkdir()
    (work / 'lean/.lake/packages').symlink_to(HERE / '.lake/packages')
    (work / 'out').mkdir()


def translate(work: Path) -> None:
    """Extract the crate and compile the generated Lean, before any proof."""
    generated = extract(work, work / 'out', echo=False)
    (work / 'lean/PostingsKernel/Generated.lean').write_text(generated, encoding='utf-8')
    build = lake_build(work / 'lean', 'PostingsKernel.Generated')
    if build.returncode != 0:
        print(build.stdout, flush=True)
        fail('the generated Lean does not compile')


def check(mutant: Mutant, work: Path) -> None:
    set_up(work)
    path = work / KERNEL / 'src/lib.rs'
    source = path.read_text(encoding='utf-8')
    try:
        mutated = mutate(source, mutant)
    except ValueError as error:
        fail(f'{mutant.name}: {error}')
    path.write_text(mutated, encoding='utf-8')
    print(*difflib.unified_diff(source.splitlines(), mutated.splitlines(), 'original', 'mutant', lineterm=''), sep='\n')

    tests = attempt(['cargo', 'test'], work, env={'CARGO_TARGET_DIR': str(work / 'target')})
    if tests.returncode == 0 or not re.search('^test result: FAILED', tests.stdout, re.MULTILINE):
        print(tests.stdout, flush=True)
        fail(f'{mutant.name}: the mutant is not observably wrong')
    for test in re.findall(r"^thread '(tests::[a-z_]*)'.*panicked at", tests.stdout, re.MULTILINE):
        print(f'observably wrong: {test}', flush=True)

    translate(work)
    build = lake_build(work / 'lean')
    if build.returncode == 0:
        fail(f'{mutant.name}: the proofs still pass')
    try:
        failed = failed_theorems(build.stdout, (HERE / 'PostingsKernel/Proofs.lean').read_text(encoding='utf-8'))
    except ValueError as error:
        print(build.stdout, flush=True)
        fail(f'{mutant.name}: {error}')
    if failed != {mutant.theorem}:
        print(build.stdout, flush=True)
        fail(f'{mutant.name}: expected {mutant.theorem} to fail, got: {", ".join(sorted(failed)) or "none"}')
    print(f'killed in {mutant.theorem}:')
    # Each error up to its goal, or to the next progress line of Lake.
    goals = re.finditer(
        r'^error: PostingsKernel/Proofs.*?(?:^⊢[^\n]*|(?=^[✔✖\u2139⚠] )|\Z)', build.stdout, re.MULTILINE | re.DOTALL
    )
    print(*'\n'.join(m[0] for m in goals).splitlines()[:40], sep='\n', flush=True)


def main() -> None:
    install_tools()
    prepare_lake()
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        step('control: the unmodified crate')
        control = work / 'control'
        set_up(control)
        translate(control)
        build = lake_build(control / 'lean')
        if build.returncode != 0:
            print(build.stdout, flush=True)
            fail('control: the proofs fail without a mutation')
        print('proofs pass')
        for mutant in MUTANTS:
            step(f'mutant {mutant.name}')
            check(mutant, work / mutant.name)
    step('all mutants killed')


app = command(main, __doc__)

if __name__ == '__main__':
    app(prog_name='just aeneas mutants')
