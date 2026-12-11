#!/usr/bin/env bash
# CPU smoke test: unit tests + synthetic end-to-end analysis. No COCO, no checkpoints, no GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
$PY -m pytest -q -p no:warnings
$PY scripts/make_synthetic.py --out results/synthetic/records_lam0_s0.jsonl    --lambda-lb 0    --seed 0 --collapse 0.4
$PY scripts/make_synthetic.py --out results/synthetic/records_lam0.001_s0.jsonl --lambda-lb 0.001 --seed 1 --pos-strength 0.6
$PY scripts/make_synthetic.py --out results/synthetic/records_lam0.01_s0.jsonl  --lambda-lb 0.01 --seed 2 --pos-strength 0.5
$PY scripts/run_analysis.py results/synthetic/*.jsonl --out results/synthetic --n-perm 50 --tag "SYNTHETIC "
echo "SMOKE TEST OK -> results/synthetic/ (synthetic data, not findings)"
