#!/usr/bin/env python3
"""Experiment 3: per-POS expert disable/swap on a trained team run.

    python scripts/run_ablation.py runs/lam1e-2_s0 --coco ~/coco --feats feats --vocab vocab.json --out results/team --n-images 300
"""
import argparse, sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from pathlib import Path
from moe_interp.adapters.nndl_project import NNDLProjectAdapter
from moe_interp.analysis.ablation import run_ablation
from moe_interp.visualization import plots as P
import seaborn as sns, matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--coco", required=True); ap.add_argument("--feats", required=True); ap.add_argument("--vocab", default=None)
ap.add_argument("--out", required=True)
ap.add_argument("--n-images", type=int, default=300)
ap.add_argument("--modality", default="text", choices=["text", "image"])
ap.add_argument("--min-share", type=float, default=0.02)
ap.add_argument("--no-swap", action="store_true")
ap.add_argument("--device", default=None)
ap.add_argument("--image-condition", default="auto", choices=["auto", "real", "zero", "shuffled"],
                help="features shown at image positions; auto = from run name (zero_*/shuf_*)")
a = ap.parse_args()
for run in a.runs:
    ad = NNDLProjectAdapter(run, a.coco, a.feats, a.vocab, device=a.device, image_condition=a.image_condition, n_images=a.n_images)
    res = run_ablation(ad, modality=a.modality, min_share=a.min_share, swap=not a.no_swap)
    d = Path(a.out) / ad.model_id; res.save(d)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    sns.heatmap(res.delta_disable_pos.loc[res.active_experts], annot=True, fmt=".2f", cmap="Reds", ax=ax,
                cbar_kws={"label": "Δ loss (nats) when disabled"})
    ax.set_title(f"{ad.model_id}: disable expert → loss change by target POS ({a.modality})"); ax.set_ylabel("expert")
    P.savefig(fig, d / f"fig_ablation_expert_pos_{a.modality}")
    if not a.no_swap:
        fig, ax = plt.subplots(figsize=(5, 4.2))
        sns.heatmap(res.delta_swap.loc[res.active_experts, res.active_experts], annot=True, fmt=".2f", cmap="Reds", ax=ax,
                    cbar_kws={"label": "Δ loss (nats)"})
        ax.set_title(f"{ad.model_id}: swap i→j ({a.modality}), S={res.S if res.S is None else round(res.S, 2)}")
        ax.set_xlabel("replacement expert j"); ax.set_ylabel("original expert i")
        P.savefig(fig, d / f"fig_swap_matrix_{a.modality}")
    print(res.summary)
