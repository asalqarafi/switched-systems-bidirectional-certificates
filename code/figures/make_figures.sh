#!/bin/bash
# Regenerate every figure of the manuscript (vector PDF + 300-dpi PNG in manuscript/figures/).
# Run from anywhere; needs Python 3 with numpy, scipy, matplotlib, python-sat (for exp12_checker).
# Usage: code/figures/make_figures.sh [PYTHON]   (default: python3). Runs at most 4 scripts at once.
set -euo pipefail
cd "$(dirname "$0")"
PY=${1:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ls fig_[0-9][0-9]_*.py | xargs -P 4 -I{} nice -n 19 "$PY" {}
echo "figures written to ../../manuscript/figures/"
