"""Publication-style figures for Experiments 1 and 2 (matplotlib + seaborn).

Every function returns the matplotlib Figure; ``savefig`` writes PNG + PDF.
Colors: experts use a fixed categorical palette (tab10[:8]) so that the same
expert index has the same color across all figures of one model. Do not
compare expert indices across seeds: which expert takes which role changes
between runs.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
EXPERT_COLORS = list(plt.get_cmap("tab10").colors)


def savefig(fig, path: str | Path, dpi: int = 200) -> list[Path]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    outs = []
    for ext in (".png", ".pdf"):
        p = path.with_suffix(ext)
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        outs.append(p)
    plt.close(fig)
    return outs


def expert_pos_heatmap(counts: pd.DataFrame, normalize: str = "col", title: str = "",
                       annot: bool = True, cmap: str = "mako", lift: bool = False):
    """Expert x POS heatmap.

    normalize='col' -> P(expert | POS) (each column sums to 1): "where does a noun go?"
    normalize='row' -> P(POS | expert) (each row sums to 1): "what does expert 3 read?"
    lift=True       -> P(e|pos)/P(e), centered at 1 (diverging colormap).
    """
    ct = counts.astype(float)
    if lift:
        p_e = ct.sum(1) / ct.values.sum()
        mat = ct.div(ct.sum(0).replace(0, np.nan), axis=1).div(p_e.replace(0, np.nan), axis=0)
        kw = dict(cmap="RdBu_r", center=1.0, vmin=0, vmax=max(2.0, float(np.nanmax(mat.values))))
        label = "lift  P(e|POS) / P(e)"
    elif normalize == "col":
        mat = ct.div(ct.sum(0).replace(0, np.nan), axis=1)
        kw = dict(cmap=cmap, vmin=0, vmax=1); label = "P(expert | POS)"
    elif normalize == "row":
        mat = ct.div(ct.sum(1).replace(0, np.nan), axis=0)
        kw = dict(cmap=cmap, vmin=0, vmax=1); label = "P(POS | expert)"
    else:
        mat = ct; kw = dict(cmap=cmap); label = "count"
    fig, ax = plt.subplots(figsize=(1.0 + 0.8 * mat.shape[1], 0.6 + 0.45 * mat.shape[0]))
    sns.heatmap(mat, annot=annot, fmt=".2f", ax=ax, cbar_kws={"label": label}, linewidths=0.5, **kw)
    ax.set_xlabel("POS category"); ax.set_ylabel("expert")
    ax.set_yticklabels([f"E{i}" for i in mat.index], rotation=0)
    n = ct.sum(0).astype(int)
    ax.set_xticklabels([f"{c}\n(n={n[c]})" for c in mat.columns], rotation=0, fontsize=8)
    if title:
        ax.set_title(title)
    return fig


def expert_linguistic_bars(counts: pd.DataFrame, title: str = "", min_share: float = 0.0):
    """Stacked bars: for each expert, its POS composition P(POS | expert); bar width ~ utilization."""
    ct = counts.astype(float)
    util = ct.sum(1) / ct.values.sum()
    comp = ct.div(ct.sum(1).replace(0, np.nan), axis=0).fillna(0)
    keep = util[util >= min_share].index
    comp, util = comp.loc[keep], util.loc[keep]
    fig, ax = plt.subplots(figsize=(1.2 + 0.9 * len(keep), 3.8))
    bottom = np.zeros(len(keep))
    pal = sns.color_palette("Set2", n_colors=comp.shape[1])
    x = np.arange(len(keep))
    widths = 0.3 + 0.6 * (util.values / max(util.values.max(), 1e-9))
    for j, c in enumerate(comp.columns):
        ax.bar(x, comp[c].values, bottom=bottom, width=widths, color=pal[j], label=c, edgecolor="white", linewidth=0.5)
        bottom += comp[c].values
    ax.set_xticks(x); ax.set_xticklabels([f"E{i}\n{100*u:.0f}%" for i, u in zip(keep, util.values)], fontsize=8)
    ax.set_ylabel("P(POS | expert)"); ax.set_ylim(0, 1)
    ax.legend(ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    if title:
        ax.set_title(title)
    ax.set_xlabel("expert (label: share of text tokens; bar width ~ utilization)", fontsize=8)
    return fig


def modality_grouped_bars(table: pd.DataFrame, title: str = "", soft: bool = False):
    """Grouped bars: expert utilization for image vs text tokens."""
    a, b = ("soft_p_image", "soft_p_text") if soft else ("p_image", "p_text")
    E = len(table)
    x = np.arange(E); w = 0.38
    fig, ax = plt.subplots(figsize=(1.5 + 0.7 * E, 3.4))
    ax.bar(x - w / 2, table[a].values, w, label="image tokens", color="#4C72B0")
    ax.bar(x + w / 2, table[b].values, w, label="text tokens", color="#DD8452")
    ax.axhline(1.0 / E, ls="--", lw=0.8, color="gray", label="uniform")
    ax.set_xticks(x); ax.set_xticklabels([f"E{i}" for i in table.index])
    ax.set_ylabel("mean router prob" if soft else "share of tokens (top-1)")
    ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title)
    return fig


def modality_expert_heatmap(counts: pd.DataFrame, title: str = ""):
    """Modality x expert heatmap of P(expert | modality)."""
    ct = counts.astype(float)
    mat = ct.div(ct.sum(1).replace(0, np.nan), axis=0)
    fig, ax = plt.subplots(figsize=(1.0 + 0.75 * mat.shape[1], 1.6 + 0.5 * mat.shape[0]))
    sns.heatmap(mat, annot=True, fmt=".2f", cmap="mako", vmin=0, vmax=max(0.5, float(np.nanmax(mat.values))),
                ax=ax, cbar_kws={"label": "P(expert | modality)"}, linewidths=0.5)
    ax.set_xticklabels([f"E{i}" for i in mat.columns], rotation=0); ax.set_ylabel("")
    if title:
        ax.set_title(title)
    return fig


def baseline_null_plot(observed: float, null: np.ndarray, label: str = "MI (bits)", title: str = ""):
    fig, ax = plt.subplots(figsize=(4.2, 3))
    ax.hist(null, bins=30, color="lightgray", edgecolor="white", label="null (permutations)")
    ax.axvline(observed, color="crimson", lw=2, label=f"observed = {observed:.3f}")
    ax.set_xlabel(label); ax.set_ylabel("count"); ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title)
    return fig


def lambda_comparison(summary: pd.DataFrame, metric: str, ylabel: str = "", title: str = "", x: str = "lambda_lb"):
    """Points per seed + mean line across load-balancing coefficients (Experiment 4)."""
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    s = summary.dropna(subset=[metric]).copy()
    s["_x"] = s[x].astype(str)
    order = [str(v) for v in sorted(s[x].unique())]
    sns.stripplot(data=s, x="_x", y=metric, order=order, ax=ax, color="#4C72B0", size=6, jitter=0.1)
    means = s.groupby("_x")[metric].mean().reindex(order)
    ax.plot(range(len(order)), means.values, color="crimson", marker="_", ms=18, lw=1.2, label="mean over seeds")
    ax.set_xlabel("load-balancing coefficient λ"); ax.set_ylabel(ylabel or metric)
    ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title)
    return fig
