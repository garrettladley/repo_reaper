"""Introduce kernel bugs one at a time and check that Verus rejects each with a failed proof."""

import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from verification.cli import command, fail
from verification.verus import proofs
from verification.verus.cases import MUTANTS, Mutant

VERDICT = re.compile(r'^verification results:: \d+ verified, [1-9]\d* errors', re.MULTILINE)
FAILED_PROOF = re.compile(
    r'^error: (postcondition not satisfied|invariant not satisfied|precondition not (met|satisfied)|assertion failed'
    r'|could not prove termination|possible arithmetic).*',
    re.MULTILINE,
)
# A compile error or an exhausted solver says nothing about the mutant.
OTHER_ERROR = re.compile(r'^error(\[E\d+\]|: .*resource limit)', re.MULTILINE)


def mutate(source: str, mutant: Mutant) -> str:
    """Apply a mutant to a module, or raise ValueError unless it changes exactly one place."""
    function = re.search(
        rf'^([ \t]*)(?:pub(?:\(crate\))? )?(?:const )?fn {re.escape(mutant.function)}(?:<[^>]+>)?\(.*?^\1\}}\n',
        source,
        re.MULTILINE | re.DOTALL,
    )
    if function is None:
        raise ValueError(f'no function {mutant.function}')
    count = function[0].count(mutant.before)
    if count != 1:
        raise ValueError(f'text to replace occurs {count} times in {mutant.function}')
    if mutant.before == mutant.after:
        raise ValueError('mutation changes nothing')
    return source[: function.start()] + function[0].replace(mutant.before, mutant.after) + source[function.end() :]


def failed_proof(status: int, output: str) -> str:
    """Return the first failed proof, or raise ValueError if Verus passed or stopped for another reason."""
    if status == 0:
        raise ValueError('mutant verifies')
    error = FAILED_PROOF.search(output)
    if error is None or not VERDICT.search(output) or OTHER_ERROR.search(output):
        raise ValueError(f'rejected, but not by a failed proof\n{output}')
    return error[0]


def check(verus: Path, kernel: str, mutant: Mutant) -> str:
    with TemporaryDirectory() as work:
        source = Path(work, kernel, 'src')
        if kernel == 'text':
            # Keep the relative path to the verified OneIndexed conversions.
            shutil.copytree(proofs.ROOT / 'crates/one-indexed/src', Path(work, 'one-indexed/src'))
        shutil.copytree(proofs.kernel_source(kernel), source)
        module = source / f'{mutant.module}.rs'
        module.write_text(mutate(module.read_text(encoding='utf-8'), mutant), encoding='utf-8')
        result = subprocess.run(
            proofs.command(verus, kernel, source),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding='utf-8',
            check=False,
        )
    return failed_proof(result.returncode, result.stdout)


def main() -> None:
    # A mutant's rejection means nothing unless the original verifies.
    verus = proofs.check()
    failures = 0
    for kernel, mutants in MUTANTS.items():
        for mutant in mutants:
            try:
                print(f'ok    {mutant.name}: {check(verus, kernel, mutant)}', flush=True)
            except ValueError as error:
                failures += 1
                print(f'FAIL  {mutant.name}: {error}', flush=True)
    if failures:
        fail(f'{failures} mutant checks failed')
    print('every mutant was rejected')


app = command(main, __doc__)

if __name__ == '__main__':
    app(prog_name='just verus mutants')
