#!/usr/bin/env python3
"""Do the noun experts split by *sentence role* (subject / object of a preposition /
compound tail) rather than by what the noun depicts?

Reads routing records (one or more models), keeps NOUN text positions, labels each
noun by its syntactic context, and asks whether expert choice tracks that context
beyond what word identity alone explains (token-type baseline, as in Experiment 1).

    python scripts/noun_context.py results/real/records/*.parquet --out results/real/noun_context

Outputs
  <out>/<model>/noun_context_counts.csv     expert x context counts (nouns only)
  <out>/<model>/context_given_expert.csv    row-normalized: what each noun-expert mostly receives
  <out>/<model>/expert_given_context.csv    col-normalized: where each context goes
  <out>/<model>/noun_context_summary.json   MI, shuffle z, token-type z, n
  <out>/noun_context_by_model.csv           one row per model
  <out>/noun_context_by_condition.csv       mean / sd over seeds, by image condition
  <out>/<model>/fig_context_given_expert.png heatmap P(context | expert) for noun positions
  <out>/fig_noun_context_z.png              token-type z per model, by condition
"""
import argparse, json, sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from pathlib import Path

import numpy as np
import pandas as pd

from moe_interp.adapters import FileAdapter
from moe_interp.analysis import metrics as M
from moe_interp.data.schema import num_experts
from moe_interp.visualization import plots as P

CONTEXTS = ("subject", "prep_object", "compound_tail", "other")


def label_noun_contexts(df: pd.DataFrame) -> pd.DataFrame:
    """Return NOUN text positions with a `context` column.

    subject       = first noun of the caption ("A *man* riding ...")
    prep_object   = noun governed by a preposition, skipping determiners/adjectives
                    ("on the *beach*", "in *front* of", "a group *of* ..." -> 'of' is PREP)
    compound_tail = noun directly after another noun ("parking *lot*", "living *room*")
    other         = everything else (direct objects etc.: "riding a *horse*")
    Priority: compound_tail > prep_object > subject > other.
    """
    t = df[df["modality"] == "text"].sort_values(["sample_id", "position"])
    out = []
    for sid, g in t.groupby("sample_id", sort=False):
        pos = g["pos"].to_numpy(); idx = g.index.to_numpy()
        seen_noun = False
        for i in range(len(g)):
            if pos[i] != "NOUN":
                continue
            ctx = "other"
            if i >= 1 and pos[i - 1] == "NOUN":
                ctx = "compound_tail"
            else:
                j = i - 1
                while j >= 0 and pos[j] in ("DET", "ADJ", "ADV", "OTHER"):
                    j -= 1
                if j >= 0 and pos[j] == "PREP":
                    ctx = "prep_object"
                elif not seen_noun:
                    ctx = "subject"
            seen_noun = True
            out.append((idx[i], ctx))
    lab = pd.Series(dict(out), name="context")
    return t.loc[lab.index].assign(context=lab.to_numpy())


def condition_of(model_id: str) -> str:
    n = model_id.lower()
    return "zero" if n.startswith("zero") else "shuffled" if n.startswith("shuf") else "real"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = FileAdapter(*a.records).routing_records()
    rows = []
    for mid, sub in df.groupby("model_id", sort=False):
        E = num_experts(sub)
        nouns = label_noun_contexts(sub)
        ct = M.contingency(nouns["expert_id"], nouns["context"], range(E), CONTEXTS)
        e, c, tid = nouns["expert_id"].to_numpy(), nouns["context"].to_numpy(), nouns["token_id"].to_numpy()
        mi = M.mi_summary(ct)
        sh = M.shuffle_baseline(e, c, M.mi_stat, a.n_perm, a.seed)
        tt = M.token_type_baseline(e, c, tid, M.mi_stat, a.n_perm, a.seed)
        d = out / str(mid); d.mkdir(exist_ok=True)
        ct.to_csv(d / "noun_context_counts.csv")
        row = ct.div(ct.sum(1).replace(0, np.nan), axis=0).fillna(0); row.to_csv(d / "context_given_expert.csv")
        col = ct.div(ct.sum(0).replace(0, np.nan), axis=1).fillna(0); col.to_csv(d / "expert_given_context.csv")
        # which experts carry nouns at all (>= 8% of nouns), and what each mostly receives
        share = ct.sum(1) / ct.sum().sum()
        noun_experts = {int(k): {"noun_share": float(v), "top_context": str(row.loc[k].idxmax()),
                                 "top_context_share": float(row.loc[k].max())}
                        for k, v in share.items() if v >= 0.08}
        summ = {"model_id": str(mid), "condition": condition_of(str(mid)), "n_nouns": int(len(nouns)),
                "context_counts": {k: int(v) for k, v in ct.sum(0).items()},
                "MI_bits": mi.mi, "A_context": mi.nmi_category,
                "shuffle": sh.to_dict(), "token_type": tt.to_dict(), "noun_experts": noun_experts}
        with open(d / "noun_context_summary.json", "w") as f:
            json.dump(summ, f, indent=2)
        rows.append({"model_id": str(mid), "condition": summ["condition"], "n_nouns": summ["n_nouns"],
                     "MI_bits": mi.mi, "A_context": mi.nmi_category,
                     "MI_tokentype_null": tt.null_mean, "z_tokentype": tt.z, "z_shuffle": sh.z,
                     "n_noun_experts": len(noun_experts),
                     "max_top_context_share": max((v["top_context_share"] for v in noun_experts.values()), default=np.nan)})
        fig = P.expert_pos_heatmap(ct, "row", f"{mid}: P(context | expert), NOUN positions only")
        P.savefig(fig, d / "fig_context_given_expert")   # inside the model dir: run names contain dots
        print(f"[noun_context] {mid}: n={len(nouns)} MI={mi.mi:.3f} token-type null={tt.null_mean:.3f} z={tt.z:.1f}", flush=True)
    by_model = pd.DataFrame(rows); by_model.to_csv(out / "noun_context_by_model.csv", index=False)
    agg = by_model.groupby("condition")[["MI_bits", "MI_tokentype_null", "z_tokentype", "A_context", "max_top_context_share"]] \
        .agg(["mean", "std", "count"])
    agg.columns = ["_".join(c) for c in agg.columns]; agg.to_csv(out / "noun_context_by_condition.csv")
    # z by condition, one point per model
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    conds = ["real", "shuffled", "zero"]
    for i, cnd in enumerate(conds):
        v = by_model[by_model.condition == cnd]["z_tokentype"]
        ax.scatter(np.full(len(v), i) + np.random.default_rng(0).uniform(-0.08, 0.08, len(v)), v, s=28)
        if len(v): ax.hlines(v.mean(), i - 0.2, i + 0.2, colors="k")
    ax.set_xticks(range(len(conds))); ax.set_xticklabels(conds); ax.axhline(2, ls="--", c="grey", lw=0.8)
    ax.set_ylabel("z vs token-type baseline"); ax.set_title("expert ~ noun sentence role (nouns only)")
    P.savefig(fig, out / "fig_noun_context_z")
    print(agg.to_string())


if __name__ == "__main__":
    main()
