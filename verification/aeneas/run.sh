#!/usr/bin/env bash
# Checks the crates/postings-kernel proofs. --update regenerates the Lean first.
set -euo pipefail

# shellcheck source=verification/aeneas/tools.sh
source "$(dirname "${BASH_SOURCE[0]}")/tools.sh"

update=false
case "${1:-}" in
"") ;;
--update) update=true ;;
*) die "usage: run.sh [--update]" ;;
esac

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

install_tools

step "translating crates/postings-kernel to Lean"
extract "$repo" "$work" --locked
generated="$here/PostingsKernel/Generated.lean"
if $update; then cp "$work/Generated.lean" "$generated"; fi
diff -u "$generated" "$work/Generated.lean" ||
  die "PostingsKernel/Generated.lean is stale: run verification/aeneas/run.sh --update and repair the proofs"

step "fetching Lean dependencies"
prepare_lake

step "checking the proofs"
lake_build "$here" | tee "$work/build.log"
for theorem in intersect_spec union_spec; do
  grep -qF "'repo_reaper_postings_kernel.$theorem' depends on axioms: [propext, Classical.choice, Quot.sound]" \
    "$work/build.log" || die "no axiom report for $theorem"
done
