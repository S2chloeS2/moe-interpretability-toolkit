"""Experiment 3: functional specialization by expert ablation and swapping.

Routing specialization (Experiment 1) says which expert a POS category is
*sent to*.  This module asks whether that matters: with the router frozen,
disable expert *i* (zero its output) or make expert *j* process *i*'s tokens
(swap, gate value unchanged) and measure the change in next-token
cross-entropy, broken down by the POS of the prediction target.

Interventions are scoped to text positions by default (``modality="text"``);
``modality="image"`` tests the image prefix instead.  Evaluate on held-out
data only.

Outputs
-------
* ``delta_disable``: (expert x POS) mean loss increase when the expert is disabled,
  restricted to positions *routed to that expert* (``routed_only=True``) or to all
  positions (``routed_only=False``; shows spill-over through attention).
* ``delta_swap``: (expert i x expert j) mean loss increase on tokens routed to i
  when j processes them.
* ``S`` = sum_{i!=j} D(i->j) / ((n_active-1) sum_i D(i->0)), the proposal's
  interchangeability score, plus per-POS variants.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.schema import POS_CATEGORIES, NONLINGUISTIC_CATEGORIES, num_experts


@dataclass
class AblationResult:
    model_id: str
    modality: str
    active_experts: list[int]
    share: pd.Series                       # expert utilization in scope
    base_loss: float
    base_loss_by_pos: pd.Series
    delta_disable_pos: pd.DataFrame        # expert x POS (routed-to-expert tokens only)
    delta_disable_pos_all: pd.DataFrame    # expert x POS (all tokens)
    delta_disable: pd.Series               # expert -> mean over its routed tokens
    delta_disable_all: pd.Series           # expert -> mean over all tokens
    delta_swap: pd.DataFrame               # expert i x expert j (tokens routed to i)
    delta_swap_pos: dict = field(default_factory=dict)   # pos -> (i x j) DataFrame
    S: float | None = None
    S_by_pos: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)

    def save(self, outdir: str | Path) -> Path:
        out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
        self.delta_disable_pos.to_csv(out / f"ablation_expert_pos_{self.modality}.csv")
        self.delta_disable_pos_all.to_csv(out / f"ablation_expert_pos_all_{self.modality}.csv")
        self.delta_swap.to_csv(out / f"swap_matrix_{self.modality}.csv")
        for c, m in self.delta_swap_pos.items():
            m.to_csv(out / f"swap_matrix_{self.modality}_{c}.csv")
        pd.DataFrame({"share": self.share, "delta_disable_routed": self.delta_disable,
                      "delta_disable_all": self.delta_disable_all}).to_csv(out / f"ablation_per_expert_{self.modality}.csv")
        with open(out / f"ablation_summary_{self.modality}.json", "w") as f:
            json.dump(self.summary, f, indent=2)
        return out


def _loss_by_pos(df: pd.DataFrame, cats) -> pd.Series:
    g = df.groupby("target_pos")["loss"].mean()
    return g.reindex(cats)


def run_ablation(
    adapter,
    modality: str = "text",
    min_share: float = 0.02,
    categories: tuple[str, ...] = POS_CATEGORIES,
    swap: bool = True,
    base_records: pd.DataFrame | None = None,
    verbose: bool = True,
) -> AblationResult:
    """``adapter`` must implement InterventionCapable (expert_disabled, expert_swapped, per_token_loss)."""
    base = base_records if base_records is not None else adapter.per_token_loss()
    E = num_experts(base)
    scope = base[(base["modality"] == modality) & base["loss"].notna()].copy()
    if modality == "text":
        scope = scope[~scope["target_pos"].isin(NONLINGUISTIC_CATEGORIES) | (scope["target_pos"] == "SPECIAL")]
    key = ["sample_id", "position"]
    scope = scope.set_index(key)
    share = scope["expert_id"].value_counts(normalize=True).reindex(range(E), fill_value=0.0)
    active = [int(e) for e in range(E) if share[e] >= min_share]
    cats = [c for c in categories if c in set(scope["target_pos"])] + (["SPECIAL"] if "SPECIAL" in set(scope["target_pos"]) else [])
    base_loss = float(scope["loss"].mean())
    base_by_pos = _loss_by_pos(scope.reset_index(), cats)

    def loss_table(records: pd.DataFrame) -> pd.Series:
        r = records.set_index(key)["loss"].reindex(scope.index)
        return r

    dis_pos = pd.DataFrame(np.nan, index=range(E), columns=cats)
    dis_pos_all = pd.DataFrame(np.nan, index=range(E), columns=cats)
    dis = pd.Series(np.nan, index=range(E)); dis_all = pd.Series(np.nan, index=range(E))
    swp = pd.DataFrame(np.nan, index=range(E), columns=range(E))
    swp_pos = {c: pd.DataFrame(np.nan, index=range(E), columns=range(E)) for c in cats}

    routed = {e: scope["expert_id"] == e for e in range(E)}
    for i in active:
        if verbose:
            print(f"[ablation/{modality}] disable E{i}", flush=True)
        with adapter.expert_disabled(i, modality=modality):
            li = loss_table(adapter.per_token_loss())
        d = li - scope["loss"]
        dis[i] = float(d[routed[i]].mean()); dis_all[i] = float(d.mean())
        for c in cats:
            m = scope["target_pos"] == c
            dis_pos.loc[i, c] = float(d[routed[i] & m].mean()) if (routed[i] & m).any() else np.nan
            dis_pos_all.loc[i, c] = float(d[m].mean()) if m.any() else np.nan
        if swap:
            for j in active:
                if j == i:
                    continue
                if verbose:
                    print(f"[ablation/{modality}] swap E{i}->E{j}", flush=True)
                with adapter.expert_swapped(i, j, modality=modality):
                    lj = loss_table(adapter.per_token_loss())
                dj = lj - scope["loss"]
                swp.loc[i, j] = float(dj[routed[i]].mean())
                for c in cats:
                    m = routed[i] & (scope["target_pos"] == c)
                    swp_pos[c].loc[i, j] = float(dj[m].mean()) if m.any() else np.nan

    S, S_pos = None, {}
    if swap and len(active) >= 2:
        S = _S(swp, dis, active)
        for c in cats:
            S_pos[c] = _S(swp_pos[c], dis_pos[c], active)

    res = AblationResult(
        model_id=str(base["model_id"].iloc[0]), modality=modality, active_experts=active, share=share,
        base_loss=base_loss, base_loss_by_pos=base_by_pos,
        delta_disable_pos=dis_pos, delta_disable_pos_all=dis_pos_all, delta_disable=dis, delta_disable_all=dis_all,
        delta_swap=swp, delta_swap_pos=swp_pos, S=S, S_by_pos=S_pos,
    )
    mean_dis = float(np.nanmean(dis[active])) if active else None
    res.summary = {
        "model_id": res.model_id, "modality": modality, "n_positions": int(len(scope)),
        "active_experts": active, "share": share.tolist(), "base_loss_nats": base_loss,
        "base_loss_by_target_pos": {c: (None if np.isnan(v) else float(v)) for c, v in base_by_pos.items()},
        "mean_delta_disable_routed": mean_dis,
        "mean_delta_disable_all": float(np.nanmean(dis_all[active])) if active else None,
        "mean_delta_swap": float(np.nanmean(swp.values)) if swap and len(active) >= 2 else None,
        "S": S, "S_by_target_pos": S_pos,
        "S_reliable": bool(mean_dis is not None and mean_dis >= 0.005),
        "most_affected_pos_per_expert": {int(e): (dis_pos.loc[e].idxmax() if dis_pos.loc[e].notna().any() else None) for e in active},
        "note": "delta = loss(intervened) - loss(base) in nats, on held-out captions, router frozen. "
                "S is unreliable when the mean disable cost is < 0.005 nats (team threshold).",
    }
    return res


def _S(swp: pd.DataFrame, dis: pd.Series, active: list[int]) -> float | None:
    sw = swp.loc[active, active].values
    d = dis.loc[active].values
    denom = (len(active) - 1) * np.nansum(d)
    if not np.isfinite(denom) or denom <= 0:
        return None
    return float(np.nansum(sw) / denom)
