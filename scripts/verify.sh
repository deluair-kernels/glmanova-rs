#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== [1/5] Zero GitHub Actions Hosted CI Gate ==="
if [ -d ".github/workflows" ] && find .github/workflows -maxdepth 2 \( -name '*.yml' -o -name '*.yaml' \) | grep -q .; then
    echo "ERROR: Hosted GitHub Actions workflow files found under .github/workflows/!"
    exit 1
fi
echo "PASS: Zero hosted GitHub Actions workflows."

echo "=== [2/5] Release Build & Cargo Test Gate ==="
cargo test --release
cargo build --release --bins

echo "=== [3/5] Compile Clang -O3 C Reference ==="
clang -O3 -o target/release/glmanova-c-ref benchmarks/reference.c -lm

echo "=== [4/5] Locate Python with NumPy + SciPy ==="
PY_BIN=""
for cand in "${PYTHON:-}" python3 /usr/local/bin/python3 /opt/homebrew/bin/python3; do
    if [ -n "$cand" ] && command -v "$cand" >/dev/null 2>&1; then
        if "$cand" -c "import numpy, scipy" >/dev/null 2>&1; then
            PY_BIN="$cand"
            break
        fi
    fi
done
if [ -z "$PY_BIN" ]; then
    echo "ERROR: Could not find a Python interpreter with numpy and scipy installed."
    exit 1
fi
echo "Using Python: $PY_BIN ($("$PY_BIN" --version))"

echo "=== [5/5] Cross-Implementation Parity & Benchmark Regeneration ==="
"$PY_BIN" benchmarks/check.py

echo "=== ALL LOCAL VERIFICATION GATES PASSED ==="
