# shellcheck shell=bash
# Pinned verification tools and the steps run.sh and mutants.sh share.

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
tools="$repo/.tools"

# Keep in step with the commit in lakefile.toml. The tarball bundles Charon,
# whose rust-toolchain file names the nightly.
aeneas_release="nightly-2026.12.23-6aaefc2"
rust_nightly="nightly-2026-11-25"
elan_release="v4.5.0"

case "$(uname -s)-$(uname -m)" in
Darwin-arm64)
  aeneas_asset="aeneas-macos-aarch64.tar.gz"
  aeneas_sha256="9d3c748f3ced12a468cac58221611346c91f437c9c243be039d177ca45a45f12"
  elan_asset="elan-aarch64-apple-darwin.tar.gz"
  elan_sha256="168e74a381e01c4d6d322f04dc72ab08fec416cbfb3aaa7805f209231f61acf6"
  ;;
Linux-x86_64)
  aeneas_asset="aeneas-linux-x86_64.tar.gz"
  aeneas_sha256="cbbae7f09a6f5d4c32faf0f6a6ab62ab0b249f576a09bab44f4c0368f964b2dc"
  elan_asset="elan-x86_64-unknown-linux-gnu.tar.gz"
  elan_sha256="797beeb1244d07a6887942f85b32b5c03339c5a69adbb24ffa6ca747eb6bd5e4"
  ;;
*)
  echo "unsupported platform: $(uname -s) $(uname -m)" >&2
  exit 1
  ;;
esac

aeneas_dir="$tools/aeneas-$aeneas_release"
export ELAN_HOME="$tools/elan"
export MATHLIB_CACHE_DIR="$tools/mathlib-cache"
# Aeneas's lakefile reads CI and would recompile its whole library.
unset CI
export PATH="$ELAN_HOME/bin:$PATH"

step() { printf '\n==> %s\n' "$*"; }
die() {
  echo "error: $*" >&2
  exit 1
}

sha256_of() {
  if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

# fetch URL SHA256 DEST_DIR
fetch() {
  local url="$1" sha="$2" dest="$3" partial="$3.partial" actual
  rm -rf "$partial"
  mkdir -p "$partial/unpacked"
  curl --fail --silent --show-error --location --retry 3 --output "$partial/archive" "$url"
  actual="$(sha256_of "$partial/archive")"
  [ "$actual" = "$sha" ] || die "sha256 mismatch for $url: expected $sha, got $actual"
  tar -xzf "$partial/archive" -C "$partial/unpacked"
  rm -rf "$dest"
  mv "$partial/unpacked" "$dest"
  rm -rf "$partial"
}

install_tools() {
  mkdir -p "$tools"
  if [ ! -d "$aeneas_dir" ]; then
    step "installing Aeneas $aeneas_release"
    fetch "https://github.com/AeneasVerif/aeneas/releases/download/$aeneas_release/$aeneas_asset" \
      "$aeneas_sha256" "$aeneas_dir"
  fi
  if [ ! -x "$ELAN_HOME/bin/lake" ]; then
    step "installing elan $elan_release"
    fetch "https://github.com/leanprover/elan/releases/download/$elan_release/$elan_asset" \
      "$elan_sha256" "$tools/elan-init"
    "$tools/elan-init/elan-init" -y --no-modify-path --default-toolchain none
  fi
  if ! rustup component list --installed --toolchain "$rust_nightly" 2>/dev/null | grep -q '^rustc-dev'; then
    step "installing $rust_nightly for Charon"
    rustup toolchain install "$rust_nightly" --profile minimal \
      --component rustc-dev,llvm-tools,rust-src,miri
  fi
}

# extract WORKSPACE OUT_DIR [CARGO_ARGS...]: writes OUT_DIR/Generated.lean.
extract() {
  local workspace="$1" out="$2"
  shift 2
  # Charon needs a real compile, so use a fresh target directory.
  (cd "$workspace" && CARGO_TARGET_DIR="$out/target" "$aeneas_dir/charon" cargo --preset=aeneas \
    --dest-file "$out/Generated.llbc" -- --package repo-reaper-postings-kernel "$@")
  "$aeneas_dir/aeneas" -no-progress-bar -warnings-as-errors -backend lean \
    -dest "$out" "$out/Generated.llbc"
  [ -f "$out/Generated.lean" ] || die "Aeneas produced no Generated.lean"
}

# Fetch compiled Lean dependencies.
prepare_lake() {
  local package="$here/.lake/packages/aeneas/backends/lean/.lake" imports
  imports="$(grep -rhoE '^(public )?(meta )?import (all )?Mathlib[.A-Za-z0-9_]*' \
    "$aeneas_dir/backends/lean/Aeneas" "$aeneas_dir/backends/lean/AeneasMeta" |
    awk '{print $NF}' | sort -u)"
  # Only the Mathlib modules Aeneas imports.
  # shellcheck disable=SC2086
  (cd "$here" && lake exe cache get $imports) 2>&1 | tr '\r' '\n' | grep -v '^Downloaded: ' || return 1
  # Lake would otherwise download this build without checking its hash.
  if [ "$(cat "$package/release" 2>/dev/null)" != "$aeneas_release" ]; then
    rm -rf "$package"
    mkdir -p "$package"
    cp -Rp "$aeneas_dir/backends/lean/.lake/build" "$package/build"
    echo "$aeneas_release" >"$package/release"
  fi
}

# lake_build PROJECT [TARGETS...]
lake_build() {
  local project="$1"
  shift
  (cd "$project" && LAKE_NO_CACHE=1 lake build --wfail "$@")
}
