#!/usr/bin/env python3
"""When during training does POS specialization appear?

For each run and each saved epoch checkpoint (ckpt_ep{N}.pt, written by
scripts/train_control.py), export routing records on held-out images and compute the
Experiment-1 numbers (MI, token-type z) plus caption cross-entropy.

    python scripts/epoch_specialization.py data_cache/runs/real_lam0.01_s0 data_cache/runs/zero_lam0.01_s0 \
        --coco data_cache/coco --feats data_cache/feats --vocab data_cache/vocab.json \
        --epochs 1 2 3 4 --n-images 500 --out results/real/epochs

Outputs
  <out>/epoch_specialization.csv    one row per (run, epoch)
  <out>/fig_epoch_z.png             token-type z vs epoch, one line per run, colour = condition
  <out>/fig_epoch_ce.png            caption cross-entropy vs epoch
  <out>/records/<run>_ep<N>.parquet the records (reusable by run_analysis.py)
"""
import argparse, os, sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from pathlib import Path

import pandas as pd

from moe_interp.adapters.nndl_project import NNDLProjectAdapter
from moe_interp.analysis import linguistic as L
from moe_interp.analysis.quality import teacher_forced_quality
from moe_interp.data.schema import save_records, load_records
from moe_interp.visualization import plots as P


def condition_of(name: str) -> str:
    n = name.lower()
    return "zero" if n.startswith("zero") else "shuffled" if n.startswith("shuf") else "real"


def epoch_run_dir(run: Path, ep: int, scratch: Path, final: bool = False) -> Path:
    """evalkit.load_model wants <dir>/ckpt.pt, so expose ckpt_ep{N}.pt under a per-epoch dir.
    For the last epoch, fall back to the run's final ckpt.pt when ckpt_ep{N}.pt was not kept."""
    src = run / f"ckpt_ep{ep}.pt"
    if not src.exists() and final and (run / "ckpt.pt").exists():
        src = run / "ckpt.pt"
    if not src.exists():
        raise FileNotFoundError(src)
    d = scratch / f"{run.name}_ep{ep}"; d.mkdir(parents=True, exist_ok=True)
    link = d / "ckpt.pt"
    if link.exists() or link.is_symlink():
        link.unlink()
    os.symlink(src.resolve(), link)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--coco", required=True); ap.add_argument("--feats", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--epochs", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--n-images", type=int, default=500)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    out = Path(a.out); (out / "records").mkdir(parents=True, exist_ok=True)
    scratch = out / "_ckpt_links"
    rows = []
    for r in a.runs:
        run = Path(r)
        for ep in a.epochs:
            mid = f"{run.name}_ep{ep}"
            rec = out / "records" / f"{mid}.parquet"
            if rec.exists():
                df = load_records(rec)
            else:
                d = epoch_run_dir(run, ep, scratch, final=(ep == max(a.epochs)))
                ad = NNDLProjectAdapter(d, a.coco, a.feats, a.vocab, device=a.device,
                                        n_images=a.n_images, model_id=mid, image_condition="auto")
                df = ad.routing_records(); save_records(df, rec)
            res = L.analyze_linguistic(df, model_id=mid, n_perm=a.n_perm)
            q = teacher_forced_quality(df)
            b = res.baselines
            rows.append({"run": run.name, "condition": condition_of(run.name), "epoch": ep,
                         "MI_input": res.mi_input.mi, "A_input": res.mi_input.nmi_category,
                         "MI_input_tokentype": b["token_type_input"]["null_mean"], "z_input_tokentype": b["token_type_input"]["z"],
                         "MI_target": res.mi_target.mi, "z_target_tokentype": b["token_type_target"]["z"],
                         "H_expert_norm": res.summary.get("H_expert_text_norm"),
                         "cross_entropy_nats": q["cross_entropy_nats"], "perplexity": q["perplexity"]})
            print(f"[epoch] {mid}: z_input={rows[-1]['z_input_tokentype']:.1f} MI={res.mi_input.mi:.3f} "
                  f"CE={q['cross_entropy_nats']:.3f}", flush=True)
            pd.DataFrame(rows).to_csv(out / "epoch_specialization.csv", index=False)
    tab = pd.DataFrame(rows)
    import matplotlib.pyplot as plt
    colors = {"real": "C0", "shuffled": "C1", "zero": "C2"}
    for metric, lab, fn in (("z_input_tokentype", "z vs token-type baseline (input POS)", "fig_epoch_z"),
                            ("cross_entropy_nats", "caption cross-entropy (nats)", "fig_epoch_ce"),
                            ("MI_input", "I(expert; input POS) bits", "fig_epoch_mi")):
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        for run, g in tab.groupby("run"):
            g = g.sort_values("epoch")
            ax.plot(g["epoch"], g[metric], marker="o", color=colors[condition_of(run)], label=run)
        ax.set_xlabel("epoch"); ax.set_ylabel(lab); ax.set_xticks(sorted(tab["epoch"].unique()))
        if metric != "cross_entropy_nats":
            ax.set_ylim(bottom=0)
        ax.legend(fontsize=7); P.savefig(fig, out / fn)
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
