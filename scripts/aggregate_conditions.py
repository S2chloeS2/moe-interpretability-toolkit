"""Aggregate per-run summaries across seeds, by image condition (real / shuffled / zero).

Reads results/<tag>/analysis*/summary_by_model.csv and results/<tag>/ablation*/<run>/ablation_summary_text.json,
writes:
  results/<tag>/conditions_runs.csv      one row per run (analysis + ablation metrics joined)
  results/<tag>/conditions_summary.csv   mean / sd / n / 95% CI per condition x metric
  results/<tag>/conditions_tests.csv     Welch t-tests between conditions (only where both have n >= 2)
  results/<tag>/figures/conditions_*.png  one dot-plot per key metric
"""
import argparse, glob, json, os
import numpy as np, pandas as pd
from scipy import stats

KEY = ["cross_entropy_nats", "perplexity", "H_expert_norm", "top_expert_share",
       "MI_input", "A_input", "z_input_tokentype", "MI_target", "A_target", "z_target_tokentype",
       "jsd_image_text_bits", "n_shared", "S", "mean_delta_disable_routed", "mean_delta_swap"]
COND = {"real": "real", "shuf": "shuffled", "zero": "zero"}

def condition(run): return COND.get(run.split("_")[0], run.split("_")[0])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results/real"); a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(f"{a.results}/analysis*/summary_by_model.csv")):
        rows.append(pd.read_csv(f))
    df = pd.concat(rows, ignore_index=True).drop_duplicates("model_id")
    abl = {}
    for f in glob.glob(f"{a.results}/ablation*/*/ablation_summary_text.json"):
        d = json.load(open(f)); abl[d["model_id"]] = {k: d[k] for k in ["S", "S_reliable", "mean_delta_disable_routed", "mean_delta_swap"]}
    df = df.join(pd.DataFrame(abl).T, on="model_id")
    df.insert(1, "condition", df.model_id.map(condition))
    df = df.sort_values(["condition", "seed"])
    df.to_csv(f"{a.results}/conditions_runs.csv", index=False)

    out = []
    for c, g in df.groupby("condition"):
        for m in KEY:
            x = pd.to_numeric(g[m], errors="coerce").dropna().to_numpy(float)
            n = len(x); mean = x.mean() if n else np.nan; sd = x.std(ddof=1) if n > 1 else np.nan
            half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
            out.append(dict(condition=c, metric=m, n=n, mean=mean, sd=sd, ci95_lo=mean - half, ci95_hi=mean + half))
    summ = pd.DataFrame(out); summ.to_csv(f"{a.results}/conditions_summary.csv", index=False)

    tests = []
    conds = sorted(df.condition.unique())
    for i, c1 in enumerate(conds):
        for c2 in conds[i + 1:]:
            for m in KEY:
                x = pd.to_numeric(df[df.condition == c1][m], errors="coerce").dropna(); y = pd.to_numeric(df[df.condition == c2][m], errors="coerce").dropna()
                if len(x) >= 2 and len(y) >= 2:
                    t, p = stats.ttest_ind(x, y, equal_var=False)
                    tests.append(dict(a=c1, b=c2, metric=m, mean_a=x.mean(), mean_b=y.mean(), diff=x.mean() - y.mean(), t=t, p=p, n_a=len(x), n_b=len(y)))
    pd.DataFrame(tests).to_csv(f"{a.results}/conditions_tests.csv", index=False)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs(f"{a.results}/figures", exist_ok=True)
    panels = [("z_input_tokentype", "input-POS alignment z (vs token-type baseline)"),
              ("z_target_tokentype", "target-POS alignment z (vs token-type baseline)"),
              ("MI_input", "MI(expert; input POS) bits"), ("MI_target", "MI(expert; target POS) bits"),
              ("jsd_image_text_bits", "image-vs-text routing JSD (bits)"), ("S", "ablation score S"),
              ("cross_entropy_nats", "val cross-entropy (nats)"), ("H_expert_norm", "normalised expert entropy")]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    order = [c for c in ["real", "shuffled", "zero"] if c in conds]
    for ax, (m, title) in zip(axes.ravel(), panels):
        for k, c in enumerate(order):
            y = pd.to_numeric(df[df.condition == c][m], errors="coerce").dropna().to_numpy(float)
            ax.scatter(np.full(len(y), k) + np.linspace(-0.08, 0.08, len(y)), y, s=40, zorder=3)
            if len(y): ax.hlines(y.mean(), k - 0.25, k + 0.25, color="k", lw=2)
        if m.startswith("z_"): ax.axhline(1.96, ls="--", c="grey", lw=1); ax.axhline(0, c="grey", lw=0.5)
        ax.set_xticks(range(len(order))); ax.set_xticklabels(order); ax.set_title(title, fontsize=10)
    fig.suptitle("Control conditions, one dot per seed; bar = mean", fontsize=12); fig.tight_layout()
    fig.savefig(f"{a.results}/figures/conditions_by_seed.png", dpi=150); plt.close(fig)

    piv = summ.pivot(index="metric", columns="condition", values="mean").reindex(KEY)
    ns = summ.pivot(index="metric", columns="condition", values="n").reindex(KEY)
    print(piv.round(3).to_string()); print("\nn per condition:", ns.iloc[0].to_dict())
    print(f"\nwrote {a.results}/conditions_{{runs,summary,tests}}.csv and figures/conditions_by_seed.png")

if __name__ == "__main__":
    main()
