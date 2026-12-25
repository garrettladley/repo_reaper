#!/usr/bin/env bash
# Verifies the planner, position, search and text kernels with a pinned Verus, installing it if missing.
#
#   verification/verus/run.sh [path/to/lib.rs] [extra verus flags...]
set -euo pipefail

version=0.2026.12.20.7c69201
toolchain=1.100.1

case "$(uname -s)-$(uname -m)" in
Darwin-arm64)
    platform=arm64-macos
    sha256=2b4d17369c8e8e19d20455cda8ac057685c0f0735483ea964f99f4c7ba56627c
    ;;
Linux-x86_64)
    platform=x86-linux
    sha256=eadaef1792343e7bb8c220d63411d228d898085f5a66bca79e15754cf443b365
    ;;
*)
    echo "no pinned Verus build for $(uname -s) $(uname -m)" >&2
    exit 1
    ;;
esac

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
install_dir=$root/.tools/verus-$version
verus=$install_dir/verus-$platform/verus

if [[ ! -x $verus ]]; then
    archive=verus-$version-$platform.zip
    mkdir -p "$install_dir"
    download=$(mktemp -d "$install_dir/download.XXXXXX")
    trap 'rm -rf "$download"' EXIT
    echo "installing Verus $version into $install_dir" >&2
    curl --fail --silent --show-error --location --retry 3 --output "$download/$archive" \
        "https://github.com/verus-lang/verus/releases/download/release/$version/$archive"
    echo "$sha256  $download/$archive" | shasum -a 256 -c - >&2
    unzip -q "$download/$archive" -d "$download"
    rm -rf "$install_dir/verus-$platform"
    mv "$download/verus-$platform" "$install_dir/"
fi

if ! rustup run "$toolchain" rustc --version >/dev/null 2>&1; then
    rustup toolchain install "$toolchain" --profile minimal --no-self-update >&2
fi

if [[ $# -eq 0 ]]; then
    for name in plan position search text; do
        "$verus" "$root/crates/$name-kernel/src/lib.rs" --crate-type lib --crate-name "repo_reaper_${name}_kernel" \
            --edition 2024 --no-cheating --no-external-by-default --num-threads "${VERUS_THREADS:-3}"
    done
    exit 0
fi
source_file=$1
shift

# --no-cheating rejects assume, admit, external_body and axioms.
# --no-external-by-default checks every function, annotated or not.
"$verus" "$source_file" --crate-type lib --crate-name repo_reaper_plan_kernel --edition 2024 \
    --no-cheating --no-external-by-default "$@"
