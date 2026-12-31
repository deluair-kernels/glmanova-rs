#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  ""|--measure) ;;
  *) echo "usage: ./scripts/verify.sh [--measure]" >&2; exit 2 ;;
esac

if [[ -d .github/workflows ]] && find .github/workflows -type f \( -name '*.yml' -o -name '*.yaml' \) -print | grep .; then
  echo "Hosted workflow found" >&2
  exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.events\.jsonl|\.last\.md|.*\.(DONE|log|dta)|target/.*|__pycache__/.*)$'; then
  echo "Tracked runner or build output" >&2
  exit 1
fi
git diff --check
git diff --cached --check
export RUSTFLAGS="-C target-cpu=native"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE
PY_BIN="${PYTHON:-/tmp/sota-venv/bin/python}"
if ! command -v "$PY_BIN" >/dev/null; then PY_BIN=python3; fi
"$PY_BIN" -c 'import numpy, scipy, pandas, statsmodels'
cargo test --locked --release
cargo build --locked --release --bins
clang -O3 -mcpu=native benchmarks/reference.c -lm -o target/release/glmanova-c-ref
clang -O3 -mcpu=native benchmarks/interaction.c -lm -o target/interaction
BENCH_RUNS=1 BENCH_WARMUP=1 "$PY_BIN" benchmarks/check.py
if [[ "${1:-}" == --measure ]]; then
  "$PY_BIN" benchmarks/measure.py
fi
"$PY_BIN" benchmarks/validate.py "$@"
echo "All local verification gates passed."
