#!/usr/bin/env bash
# Checks that broken variants of crates/postings-kernel fail the proofs.
set -euo pipefail

# shellcheck source=verification/aeneas/tools.sh
source "$(dirname "${BASH_SOURCE[0]}")/tools.sh"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

install_tools
prepare_lake

# setup DIR: copy the crate and the Lean project.
setup() {
  mkdir -p "$1/crates" "$1/lean/.lake" "$1/out"
  cp -R "$repo/crates/postings-kernel" "$1/crates/"
  {
    printf '[workspace]\nmembers = ["crates/postings-kernel"]\nresolver = "3"\n'
    # The crate inherits its version, edition and license.
    sed -n '/^\[workspace\.package\]$/,/^$/p' "$repo/Cargo.toml"
    printf '[workspace.lints.clippy]\n'
  } >"$1/Cargo.toml"
  cp -R "$here/PostingsKernel" "$here/PostingsKernel.lean" "$here/lakefile.toml" \
    "$here/lake-manifest.json" "$here/lean-toolchain" "$1/lean/"
  ln -s "$here/.lake/packages" "$1/lean/.lake/packages"
}

# translate DIR: extract and compile the generated Lean.
translate() {
  extract "$1" "$1/out" >"$1/extract.log" 2>&1 || { cat "$1/extract.log"; return 1; }
  cp "$1/out/Generated.lean" "$1/lean/PostingsKernel/Generated.lean"
  lake_build "$1/lean" PostingsKernel.Generated >"$1/generated.log" 2>&1 ||
    { cat "$1/generated.log"; return 1; }
}

# mutant NAME THEOREM PERL_SUBSTITUTION
# The substitution must apply once and break only THEOREM.
mutant() {
  local name="$1" expected="$2" substitution="$3" dir="$work/$1" failed
  step "mutant $name"
  setup "$dir"
  perl -0777 -i -pe "\$n = ($substitution); END { exit(\$n == 1 ? 0 : 1) }" \
    "$dir/crates/postings-kernel/src/lib.rs" || die "$name: the mutation did not apply exactly once"
  if diff -u "$repo/crates/postings-kernel/src/lib.rs" "$dir/crates/postings-kernel/src/lib.rs"; then
    die "$name: the mutation changed nothing"
  fi
  if (cd "$dir" && CARGO_TARGET_DIR="$dir/target" cargo test) >"$dir/test.log" 2>&1 ||
    ! grep -q '^test result: FAILED' "$dir/test.log"; then
    cat "$dir/test.log"
    die "$name: the mutant is not observably wrong"
  fi
  sed -n "s/^thread '\(tests::[a-z_]*\)'.*panicked at.*/observably wrong: \1/p" "$dir/test.log"
  translate "$dir" || die "$name: failed before reaching the proofs"

  if lake_build "$dir/lean" >"$dir/build.log" 2>&1; then
    die "$name: the proofs still pass"
  fi
  if grep -E '^error: ' "$dir/build.log" |
    grep -vE '^error: (PostingsKernel/Proofs\.lean:[0-9]+:|build failed$|Lean exited with code 1$)'; then
    die "$name: failed outside the proofs"
  fi
  if grep -iE 'error.*unknown (identifier|constant)' "$dir/build.log"; then
    die "$name: a definition went missing, so no proof was tested"
  fi
  # Map error lines to theorem names.
  failed="$(sed -nE 's/^error: PostingsKernel\/Proofs\.lean:([0-9]+):.*/\1/p' "$dir/build.log" |
    while read -r line; do
      head -n "$line" "$dir/lean/PostingsKernel/Proofs.lean" | sed -nE 's/^theorem ([^ ]+).*/\1/p' | tail -n 1
    done | sort -u | tr '\n' ' ')"
  [ "$failed" = "$expected " ] || { cat "$dir/build.log"; die "$name: expected $expected to fail, got: $failed"; }
  echo "killed in $expected:"
  sed -n '/^error: PostingsKernel\/Proofs/,/^⊢/p' "$dir/build.log" | head -n 40
}

step "control: the unmodified crate"
setup "$work/control"
translate "$work/control" || die "control: extraction failed"
lake_build "$work/control/lean" >"$work/control/build.log" 2>&1 ||
  { cat "$work/control/build.log"; die "control: the proofs fail without a mutation"; }
echo "proofs pass"

# shellcheck disable=SC2016 # Perl expands these, not the shell.
{
  # Keeps `j` in use so the generated signature does not change.
  mutant union-drops-tail union_spec \
    's/    (append_from\(&mut out, right, j\);)\n/    if j > right.len() {\n        $1\n    }\n/'
  mutant intersect-advances-wrong-side intersect_loop_spec \
    's/(if l < r \{\n +)i( \+= 1;)/$1j$2/'
  mutant union-repeats-shared-value union_loop_spec \
    's/(pub fn union.*?else \{\n +out\.push\(l\);\n +i \+= 1;\n) +j \+= 1;\n/$1/s'
  mutant append-reads-past-end append_from_spec \
    's/while i < list\.len\(\)/while i <= list.len()/'
}

step "all mutants killed"
