#!/usr/bin/env bash
# Rebuild the cloud development environment without changing either historical Python environment.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(uname -sm) = "Linux x86_64" ]]
ws="${TFCD_WORKSPACE:-/workspace}"
root="$ws/.cadence-tools/rust-1.95.0"
cache="$ws/.cadence-cache/rust"
dev="$ws/.cadence-envs/tfcd-runtime"
unset VIRTUAL_ENV PYTHONPATH RUSTFLAGS CARGO_TARGET_DIR
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PIP_CACHE_DIR="$ws/.cadence-cache/pip" PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p "$cache" "$root"
if [[ ! -e "$root/.complete" ]]; then
  tmp=$(mktemp -d "$cache/install.XXXXXXXX")
  trap 'rm -rf -- "$tmp"' EXIT
  while read -r component sha; do
    dist="$component-1.95.0-x86_64-unknown-linux-gnu"
    file="$dist.tar.xz"
    if [[ ! -e "$cache/$file" ]]; then
      curl -fsSL --retry 3 "https://static.rust-lang.org/dist/2026-04-16/$file" -o "$tmp/$file"
      echo "$sha  $tmp/$file" | sha256sum --check -
      mv -n "$tmp/$file" "$cache/$file"
    fi
    echo "$sha  $cache/$file" | sha256sum --check -
    tar -xJf "$cache/$file" -C "$tmp"
    "$tmp/$dist/install.sh" --prefix="$root" --disable-ldconfig
    rm -rf -- "$tmp/$dist"
  done <<'RUST_COMPONENTS'
rustc 8426a3d170a5879f5682f5fbdd024a1779b3951e7baba685af2d6dc32a6dfc15
rust-std 047ea7098803d3500fa1072e9cee5392697e21525559e4458128a2bf874aa382
cargo e74edd2cf7d0f1f1383b4f00eb90c843750bc489e2ccf7214e6476678a907425
rustfmt f1b2a7301513ffdd95ebf22ebbdd932e4d17fc806f748d93924740d0297b1396
clippy ac779bc9839dd47180806b133e4e2563c4a34716284cd5b8fede8ef289f452ca
RUST_COMPONENTS
  touch "$root/.complete"
fi
python3.12 -m venv "$dev"
export PATH="$root/bin:$dev/bin:$PATH"
rustc -V
cargo clippy --version
python -m pip install numpy==2.5.5 hypothesis==6.177.1 pytest==9.2.0 mypy==2.5.0 ruff==0.17.8 \
    setuptools==82.0.1 wheel==0.46.3 build==1.4.0
python -m pip install --no-build-isolation --no-deps --force-reinstall .
python -m pip check
tfcd-runtime self-test
