"""End-to-end analysis of routing records: Experiments 1, 2 (+ quality) and figures.

``analyze_records(df, outdir)`` groups records by model_id and writes, per model,
CSV tables, JSON summaries and figures; plus cross-model summary tables that
are the inputs to the load-balancing comparison (Experiment 4).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import linguistic as L
from . import modality as Mo
from .quality import teacher_forced_quality
from ..visualization import plots as P


def analyze_records(df: pd.DataFrame, outdir: str | Path, n_perm: int = 200, seed: int = 0,
                    figures: bool = True, tag: str = "", verbose: bool = True) -> dict:
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    ling, mods, qual = [], [], []
    for mid, sub in df.groupby("model_id", sort=False):
        d = out / str(mid); d.mkdir(exist_ok=True)
        if verbose:
            print(f"[analysis] {mid}: {len(sub)} records", flush=True)
        r = L.analyze_linguistic(sub, model_id=str(mid), n_perm=n_perm, seed=seed); r.save(d); ling.append(r)
        m = Mo.analyze_modality(sub, model_id=str(mid)); m.save(d); mods.append(m)
        q = teacher_forced_quality(sub); q["model_id"] = str(mid); qual.append(q)
        with open(d / "quality_summary.json", "w") as f:
            json.dump(q, f, indent=2)
        if figures:
            t = f"{tag}{mid}".strip()
            P.savefig(P.expert_pos_heatmap(r.counts_input, "col", f"{t}: P(expert | input POS)"), d / "fig_expert_pos_input_col")
            P.savefig(P.expert_pos_heatmap(r.counts_target, "col", f"{t}: P(expert | target POS)"), d / "fig_expert_pos_target_col")
            P.savefig(P.expert_pos_heatmap(r.counts_input, lift=True, title=f"{t}: lift (input POS)"), d / "fig_expert_pos_input_lift")
            P.savefig(P.expert_linguistic_bars(r.counts_input, f"{t}: POS composition per expert"), d / "fig_expert_linguistic_bars")
            P.savefig(P.modality_grouped_bars(m.table, f"{t}: expert utilization by modality"), d / "fig_modality_bars")
            P.savefig(P.modality_expert_heatmap(m.counts, f"{t}: P(expert | modality)"), d / "fig_modality_heatmap")
    ls, ms = L.summarize_models(ling), Mo.summarize_models(mods)
    qs = pd.DataFrame([{k: v for k, v in q.items() if not isinstance(v, dict)} for q in qual])
    summary = ls.merge(ms, on=["model_id", "seed", "lambda_lb"], how="outer").merge(qs, on="model_id", how="outer")
    summary.to_csv(out / "summary_by_model.csv", index=False)
    if figures and summary["lambda_lb"].nunique() > 1:
        for metric, lab in (("A_input", "A = I(E;POS)/H(POS), input POS"), ("A_target", "A, target POS"),
                            ("jsd_image_text_bits", "JSD(image, text) bits"), ("H_expert_norm", "normalized H(expert), text"),
                            ("cross_entropy_nats", "caption CE (nats)")):
            if metric in summary:
                P.savefig(P.lambda_comparison(summary, metric, lab, f"{tag}{metric} vs λ"), out / f"fig_lambda_{metric}")
    return {"linguistic": ling, "modality": mods, "quality": qual, "summary": summary}
