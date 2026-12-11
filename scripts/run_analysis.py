#!/usr/bin/env python3
"""Experiments 1 + 2 (+ teacher-forced quality) from routing-record files.

    python scripts/run_analysis.py results/synthetic/records.jsonl --out results/synthetic
    python scripts/run_analysis.py records/*.parquet --out results/team --n-perm 500
"""
import argparse, sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from moe_interp.adapters import FileAdapter
from moe_interp.analysis.pipeline import analyze_records

ap = argparse.ArgumentParser()
ap.add_argument("records", nargs="+")
ap.add_argument("--out", required=True)
ap.add_argument("--n-perm", type=int, default=200)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-figures", action="store_true")
ap.add_argument("--tag", default="", help="prefix for figure titles, e.g. 'SYNTHETIC '")
a = ap.parse_args()
df = FileAdapter(*a.records).routing_records()
res = analyze_records(df, a.out, n_perm=a.n_perm, seed=a.seed, figures=not a.no_figures, tag=a.tag)
print(res["summary"].to_string(index=False))
