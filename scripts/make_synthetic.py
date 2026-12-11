#!/usr/bin/env python3
"""Write synthetic routing records (for smoke tests / demos). Output is labelled synthetic."""
import argparse, sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from moe_interp.data.synthetic import generate_synthetic_records
from moe_interp.data.schema import save_records

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/synthetic/records.jsonl")
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--pos-strength", type=float, default=0.7)
ap.add_argument("--modality-strength", type=float, default=0.8)
ap.add_argument("--collapse", type=float, default=0.0)
ap.add_argument("--lambda-lb", type=float, default=0.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--model-id", default=None)
a = ap.parse_args()
mid = a.model_id or f"synthetic_lam{a.lambda_lb}_s{a.seed}"
df = generate_synthetic_records(a.n, pos_strength=a.pos_strength, modality_strength=a.modality_strength,
                                collapse=a.collapse, model_id=mid, seed=a.seed, lambda_lb=a.lambda_lb)
print(save_records(df, a.out), len(df), "records")
