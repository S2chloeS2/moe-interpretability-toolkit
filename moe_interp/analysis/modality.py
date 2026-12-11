"""Experiment 2: image-token vs text-token routing.

Per model: expert utilization by modality (hard top-1 counts and soft mean
router probability), routing entropy, Jensen-Shannon divergence between the
image and text expert distributions, per-expert modality preference, and
MaxVio (load imbalance) per modality.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.schema import num_experts, router_prob_matrix
from . import metrics as M


@dataclass
class ModalityResult:
    model_id: str
    n_experts: int
    table: pd.DataFrame      # expert rows: p_image, p_text, soft_p_image, soft_p_text, log2_ratio, p_image_given_expert
    counts: pd.DataFrame     # modality x expert counts
    summary: dict = field(default_factory=dict)

    def save(self, outdir: str | Path) -> Path:
        out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
        self.table.to_csv(out / "modality_expert_table.csv")
        self.counts.to_csv(out / "modality_expert_counts.csv")
        with open(out / "modality_summary.json", "w") as f:
            json.dump(self.summary, f, indent=2)
        return out


def maxvio(counts: np.ndarray) -> float:
    """(max_i c_i - mean c) / mean c; 0 = perfectly balanced."""
    c = np.asarray(counts, float)
    if c.sum() <= 0:
        return float("nan")
    m = c.mean()
    return float((c.max() - m) / m)


def analyze_modality(df: pd.DataFrame, model_id: str | None = None, modalities=("image", "text")) -> ModalityResult:
    if model_id is not None:
        df = df[df["model_id"] == model_id]
    else:
        ids = df["model_id"].unique()
        if len(ids) != 1:
            raise ValueError(f"pass model_id; records contain {len(ids)} models")
        model_id = str(ids[0])
    E = num_experts(df)
    experts = list(range(E))
    d = df[df["modality"].isin(modalities)]
    ct = M.contingency(d["modality"], d["expert_id"], modalities, experts)   # modality x expert
    hard = {m: ct.loc[m].to_numpy(float) for m in modalities}
    p_hard = {m: hard[m] / hard[m].sum() if hard[m].sum() else np.full(E, np.nan) for m in modalities}

    soft = {}
    has_probs = len(d) and len(d["router_probs"].iloc[0]) == E
    for m in modalities:
        sub = d[d["modality"] == m]
        soft[m] = router_prob_matrix(sub).mean(0) if (has_probs and len(sub)) else np.full(E, np.nan)

    n_img, n_txt = hard["image"].sum(), hard["text"].sum()
    p_mod = np.array([n_img, n_txt]) / max(n_img + n_txt, 1)
    # P(image | expert e), vs base rate P(image)
    p_img_given_e = np.divide(hard["image"], hard["image"] + hard["text"],
                              out=np.full(E, np.nan), where=(hard["image"] + hard["text"]) > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log2_ratio = np.log2(p_hard["image"] / p_hard["text"])
    table = pd.DataFrame({
        "n_image": hard["image"].astype(int), "n_text": hard["text"].astype(int),
        "p_image": p_hard["image"], "p_text": p_hard["text"],
        "soft_p_image": soft["image"], "soft_p_text": soft["text"],
        "log2_ratio_image_over_text": log2_ratio,
        "p_image_given_expert": p_img_given_e,
        "image_base_rate": p_mod[0],
    }, index=pd.Index(experts, name="expert_id"))
    pref = np.where(np.isnan(log2_ratio), "unused", np.where(log2_ratio > 1, "image", np.where(log2_ratio < -1, "text", "shared")))
    table["preference"] = pref

    mi_mod = M.mi_summary(ct.values)
    summary = {
        "model_id": model_id,
        "seed": int(df["seed"].iloc[0]) if len(df) else None,
        "lambda_lb": float(df["lambda_lb"].iloc[0]) if len(df) else None,
        "n_experts": E,
        "n_image_tokens": int(n_img), "n_text_tokens": int(n_txt),
        "utilization_image": p_hard["image"].tolist(), "utilization_text": p_hard["text"].tolist(),
        "H_image_bits": M.entropy(hard["image"]), "H_text_bits": M.entropy(hard["text"]),
        "H_image_norm": M.normalized_entropy(hard["image"]), "H_text_norm": M.normalized_entropy(hard["text"]),
        "jsd_image_text_bits": M.jsd(hard["image"], hard["text"]),
        "jsd_soft_image_text_bits": M.jsd(soft["image"], soft["text"]) if has_probs else None,
        "mi_expert_modality_bits": mi_mod.mi,
        "nmi_expert_given_modality": mi_mod.nmi_expert,   # fraction of routing entropy explained by modality
        "maxvio_image": maxvio(hard["image"]), "maxvio_text": maxvio(hard["text"]),
        "n_active_image": int((p_hard["image"] >= 0.01).sum()), "n_active_text": int((p_hard["text"] >= 0.01).sum()),
        "n_image_preferring": int((pref == "image").sum()), "n_text_preferring": int((pref == "text").sum()),
        "n_shared": int((pref == "shared").sum()),
        "note": "preference: |log2 P(e|image)/P(e|text)| > 1 (i.e. >2x). JSD in bits, 0..1.",
    }
    return ModalityResult(model_id, E, table, ct, summary)


def summarize_models(results: list[ModalityResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        s = r.summary
        rows.append({k: s[k] for k in (
            "model_id", "seed", "lambda_lb", "H_image_norm", "H_text_norm", "jsd_image_text_bits",
            "nmi_expert_given_modality", "maxvio_image", "maxvio_text", "n_active_image", "n_active_text",
            "n_image_preferring", "n_text_preferring", "n_shared")})
    return pd.DataFrame(rows)
