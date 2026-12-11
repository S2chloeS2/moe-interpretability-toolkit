#!/usr/bin/env python3
"""Export routing records from trained team runs (JHshin6688/nndl_project checkpoints).

    python scripts/export_records.py runs/lam1e-2_s0 runs/lam0_s0 --coco ~/coco --feats feats --vocab vocab.json --out records/
"""
import argparse, sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from pathlib import Path
from moe_interp.adapters.nndl_project import NNDLProjectAdapter
from moe_interp.data.schema import save_records

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--coco", required=True)
ap.add_argument("--feats", required=True)
ap.add_argument("--vocab", default=None)
ap.add_argument("--out", default="records")
ap.add_argument("--n-images", type=int, default=1000, help="val2017 images (all captions of each); 0 = all 5000")
ap.add_argument("--device", default=None)
ap.add_argument("--image-condition", default="auto", choices=["auto", "real", "zero", "shuffled"],
                help="features shown at image positions; auto = from run name (zero_*/shuf_*)")
ap.add_argument("--format", default="parquet", choices=["parquet", "jsonl", "csv"])
a = ap.parse_args()
for run in a.runs:
    ad = NNDLProjectAdapter(run, a.coco, a.feats, a.vocab, device=a.device, image_condition=a.image_condition, n_images=(a.n_images or None))
    df = ad.routing_records()
    p = save_records(df, Path(a.out) / f"{Path(run).name}.{a.format}")
    print(p, len(df), "records")
