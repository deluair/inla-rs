#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows \( -name '*.yml' -o -name '*.yaml' \) -print)" ]]; then
  echo 'Hosted workflows are forbidden' >&2
  exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.(DONE|log|dta)|target/.*|__pycache__/.*)$'; then
  echo 'Tracked runner artifacts' >&2
  exit 1
fi
export RUSTFLAGS="-C target-cpu=native"
export CLANGFLAGS="-O3 -mcpu=native -ffp-contract=off"
if [[ $(uname -m) == x86_64 ]]; then export CLANGFLAGS="-O3 -march=native -ffp-contract=off"; fi
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python=${PYTHON:-/tmp/sota-venv/bin/python}
if [[ ! -x "$python" ]]; then python=python3; fi
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo build --locked --release
cargo test --locked --release
clang -std=c11 -Wall -Wextra -Werror -pthread $CLANGFLAGS benchmarks/reference.c -o target/reference
"$python" benchmarks/check.py
