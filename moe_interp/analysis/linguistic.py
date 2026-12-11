"""Experiment 1: linguistic expert specialization.

For one model (one ``model_id``) and the *text* positions of its routing
records, this module computes:

* expert x POS contingency tables, for the POS of the input token and for the
  POS of the next-token target (both matter: see ``data/pos.py``);
* expert utilization and routing entropy, overall and per POS category;
* mutual information I(E;POS) and three normalizations (I/H(POS) is the
  proposal's alignment score A);
* lift = P(e|pos)/P(e), i.e. specialization relative to overall utilization;
* two null baselines: a frequency-preserving label shuffle and a
  token-type (word-consistent, POS-blind) baseline.

Nothing here is causal: an association between routing and POS says what the
router *tracks*, not what the expert *does*. Experiment 3 (ablation) tests
function.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.schema import POS_CATEGORIES, NONLINGUISTIC_CATEGORIES, num_experts
from . import metrics as M


@dataclass
class LinguisticResult:
    model_id: str
    n_tokens: int
    n_experts: int
    counts_input: pd.DataFrame          # expert x POS (input token)
    counts_target: pd.DataFrame         # expert x POS (prediction target)
    utilization: pd.Series              # P(e) over text positions
    entropy_by_pos: pd.DataFrame        # H(E | pos=c), normalized, n
    mi_input: M.MIResult
    mi_target: M.MIResult
    lift_input: pd.DataFrame
    lift_target: pd.DataFrame
    baselines: dict = field(default_factory=dict)   # name -> BaselineResult.to_dict()
    summary: dict = field(default_factory=dict)

    def save(self, outdir: str | Path) -> Path:
        out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
        self.counts_input.to_csv(out / "expert_pos_counts_input.csv")
        self.counts_target.to_csv(out / "expert_pos_counts_target.csv")
        row_norm(self.counts_input).to_csv(out / "pos_given_expert_input.csv")
        col_norm(self.counts_input).to_csv(out / "expert_given_pos_input.csv")
        row_norm(self.counts_target).to_csv(out / "pos_given_expert_target.csv")
        col_norm(self.counts_target).to_csv(out / "expert_given_pos_target.csv")
        self.lift_input.to_csv(out / "lift_input.csv")
        self.lift_target.to_csv(out / "lift_target.csv")
        self.utilization.rename("p").to_csv(out / "expert_utilization_text.csv")
        self.entropy_by_pos.to_csv(out / "routing_entropy_by_pos.csv")
        with open(out / "linguistic_summary.json", "w") as f:
            json.dump(self.summary, f, indent=2)
        return out


def row_norm(ct: pd.DataFrame) -> pd.DataFrame:
    s = ct.sum(1).replace(0, np.nan)
    return ct.div(s, axis=0).fillna(0.0)


def col_norm(ct: pd.DataFrame) -> pd.DataFrame:
    s = ct.sum(0).replace(0, np.nan)
    return ct.div(s, axis=1).fillna(0.0)


def text_positions(df: pd.DataFrame, exclude: tuple[str, ...] = NONLINGUISTIC_CATEGORIES,
                   target: bool = False) -> pd.DataFrame:
    """Text positions with a linguistic (input or target) POS category."""
    col = "target_pos" if target else "pos"
    return df[(df["modality"] == "text") & (~df[col].isin(exclude))]


def analyze_linguistic(
    df: pd.DataFrame,
    model_id: str | None = None,
    n_perm: int = 200,
    seed: int = 0,
    categories: tuple[str, ...] = POS_CATEGORIES,
    with_baselines: bool = True,
) -> LinguisticResult:
    if model_id is not None:
        df = df[df["model_id"] == model_id]
    else:
        ids = df["model_id"].unique()
        if len(ids) != 1:
            raise ValueError(f"pass model_id; records contain {len(ids)} models")
        model_id = str(ids[0])
    E = num_experts(df)
    experts = list(range(E))

    d_in = text_positions(df, target=False)
    d_tg = text_positions(df, target=True)
    ct_in = M.contingency(d_in["expert_id"], d_in["pos"], experts, categories)
    ct_tg = M.contingency(d_tg["expert_id"], d_tg["target_pos"], experts, categories)

    text = df[df["modality"] == "text"]
    util = text["expert_id"].value_counts(normalize=True).reindex(experts, fill_value=0.0)

    rows = []
    for c in categories:
        sub = d_in[d_in["pos"] == c]["expert_id"]
        cnt = np.bincount(sub, minlength=E) if len(sub) else np.zeros(E)
        rows.append({"pos": c, "n": int(len(sub)), "H_bits": M.entropy(cnt),
                     "H_norm": M.normalized_entropy(cnt) if len(sub) else np.nan,
                     "top_expert": int(cnt.argmax()) if len(sub) else -1,
                     "top_share": float(cnt.max() / cnt.sum()) if cnt.sum() else np.nan})
    ent = pd.DataFrame(rows).set_index("pos")

    mi_in, mi_tg = M.mi_summary(ct_in), M.mi_summary(ct_tg)
    res = LinguisticResult(
        model_id=model_id, n_tokens=int(len(text)), n_experts=E,
        counts_input=ct_in, counts_target=ct_tg, utilization=util, entropy_by_pos=ent,
        mi_input=mi_in, mi_target=mi_tg,
        lift_input=M.lift_matrix(ct_in), lift_target=M.lift_matrix(ct_tg),
    )
    if with_baselines and len(d_in) and len(d_tg):
        b = {}
        e_in, c_in = d_in["expert_id"].to_numpy(), d_in["pos"].to_numpy()
        e_tg, c_tg = d_tg["expert_id"].to_numpy(), d_tg["target_pos"].to_numpy()
        b["shuffle_input"] = M.shuffle_baseline(e_in, c_in, M.mi_stat, n_perm, seed).to_dict()
        b["shuffle_target"] = M.shuffle_baseline(e_tg, c_tg, M.mi_stat, n_perm, seed).to_dict()
        b["shuffle_within_sample_input"] = M.shuffle_baseline(
            e_in, c_in, M.mi_stat, n_perm, seed, groups=d_in["sample_id"].to_numpy()).to_dict()
        b["token_type_input"] = M.token_type_baseline(
            e_in, c_in, d_in["token_id"].to_numpy(), M.mi_stat, n_perm, seed).to_dict()
        # for the target POS the natural "type" is the *target* token
        b["token_type_target"] = M.token_type_baseline(
            e_tg, c_tg, d_tg["target_token_id"].to_numpy(), M.mi_stat, n_perm, seed).to_dict()
        res.baselines = b

    util_np = util.to_numpy()
    res.summary = {
        "model_id": model_id,
        "seed": int(df["seed"].iloc[0]) if len(df) else None,
        "lambda_lb": float(df["lambda_lb"].iloc[0]) if len(df) else None,
        "n_text_tokens": res.n_tokens,
        "n_linguistic_tokens_input": int(ct_in.values.sum()),
        "n_linguistic_tokens_target": int(ct_tg.values.sum()),
        "n_experts": E,
        "utilization_text": util_np.tolist(),
        "H_expert_text_bits": M.entropy(util_np),
        "H_expert_text_norm": M.normalized_entropy(util_np),
        "top_expert_share_text": float(util_np.max()) if len(util_np) else None,
        "n_active_experts_text": int((util_np >= 0.01).sum()),
        "input_pos": mi_in.to_dict(),
        "target_pos": mi_tg.to_dict(),
        "baselines": res.baselines,
        "pos_categories": list(categories),
        "note": "MI in bits. nmi_category = I(E;POS)/H(POS) is the proposal's alignment score A. "
                "Association is descriptive, not causal.",
    }
    return res


def summarize_models(results: list[LinguisticResult]) -> pd.DataFrame:
    """One row per model: the numbers you put in a table."""
    rows = []
    for r in results:
        s = r.summary
        b = s.get("baselines", {})
        rows.append({
            "model_id": s["model_id"], "seed": s["seed"], "lambda_lb": s["lambda_lb"],
            "n_tokens": s["n_linguistic_tokens_input"], "n_active_experts": s["n_active_experts_text"],
            "H_expert_norm": s["H_expert_text_norm"], "top_expert_share": s["top_expert_share_text"],
            "MI_input": s["input_pos"]["mi"], "A_input": s["input_pos"]["nmi_category"],
            "MI_input_shuffle": b.get("shuffle_input", {}).get("null_mean"),
            "MI_input_tokentype": b.get("token_type_input", {}).get("null_mean"),
            "z_input_tokentype": b.get("token_type_input", {}).get("z"),
            "MI_target": s["target_pos"]["mi"], "A_target": s["target_pos"]["nmi_category"],
            "MI_target_shuffle": b.get("shuffle_target", {}).get("null_mean"),
            "MI_target_tokentype": b.get("token_type_target", {}).get("null_mean"),
            "z_target_tokentype": b.get("token_type_target", {}).get("z"),
        })
    return pd.DataFrame(rows)
