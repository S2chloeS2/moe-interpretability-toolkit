"""Information-theoretic metrics for expert routing.

All entropies / mutual informations are in **bits** (log base 2).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon


# ----------------------------------------------------------------------------
# Basic quantities
# ----------------------------------------------------------------------------

def entropy(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    s = p.sum()
    if s <= 0:
        return 0.0
    p = p / s
    nz = p[p > 0]
    return float(-(nz * np.log2(nz)).sum())


def normalized_entropy(p: np.ndarray) -> float:
    """H(p) / log2(len(p)); 1 = uniform, 0 = one-hot."""
    k = len(p)
    return entropy(p) / np.log2(k) if k > 1 else 0.0


def contingency(a: Sequence, b: Sequence, a_levels: Sequence | None = None, b_levels: Sequence | None = None) -> pd.DataFrame:
    """Count table with rows = a, cols = b (optionally with fixed level order)."""
    ct = pd.crosstab(pd.Series(list(a), name="a"), pd.Series(list(b), name="b"))
    if a_levels is not None:
        ct = ct.reindex(index=list(a_levels), fill_value=0)
    if b_levels is not None:
        ct = ct.reindex(columns=list(b_levels), fill_value=0)
    return ct


def mutual_information(counts: np.ndarray | pd.DataFrame) -> float:
    """I(A;B) in bits from a contingency table."""
    n = np.asarray(counts, dtype=float)
    tot = n.sum()
    if tot <= 0:
        return 0.0
    p = n / tot
    pa = p.sum(1, keepdims=True)
    pb = p.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(p > 0, p / (pa @ pb), 1.0)
        return float((p * np.log2(ratio)).sum())


def conditional_entropy(counts: np.ndarray | pd.DataFrame) -> float:
    """H(A | B) in bits, rows = A, cols = B."""
    n = np.asarray(counts, dtype=float)
    tot = n.sum()
    if tot <= 0:
        return 0.0
    pb = n.sum(0) / tot
    h = 0.0
    for j in range(n.shape[1]):
        if pb[j] > 0:
            h += pb[j] * entropy(n[:, j])
    return float(h)


@dataclass
class MIResult:
    mi: float                    # I(E;C) bits
    h_expert: float              # H(E)
    h_category: float            # H(C)
    nmi_category: float          # I / H(C)      (the proposal's alignment score A)
    nmi_expert: float            # I / H(E)      (fraction of routing entropy explained by C)
    nmi_symmetric: float         # 2I / (H(E)+H(C))
    h_expert_given_category: float  # H(E|C)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def mi_summary(counts: np.ndarray | pd.DataFrame) -> MIResult:
    n = np.asarray(counts, dtype=float)
    mi = mutual_information(n)
    he = entropy(n.sum(1))
    hc = entropy(n.sum(0))
    return MIResult(
        mi=mi, h_expert=he, h_category=hc,
        nmi_category=mi / hc if hc > 0 else 0.0,
        nmi_expert=mi / he if he > 0 else 0.0,
        nmi_symmetric=2 * mi / (he + hc) if (he + hc) > 0 else 0.0,
        h_expert_given_category=conditional_entropy(n),
    )


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits (0..1)."""
    p = np.asarray(p, float); q = np.asarray(q, float)
    if p.sum() <= 0 or q.sum() <= 0:
        return float("nan")
    return float(jensenshannon(p / p.sum(), q / q.sum(), base=2) ** 2)


def lift_matrix(counts: pd.DataFrame) -> pd.DataFrame:
    """P(expert | category) / P(expert): >1 = over-used for that category."""
    n = counts.astype(float)
    p_e_given_c = n / n.sum(0).replace(0, np.nan)
    p_e = n.sum(1) / n.values.sum()
    return p_e_given_c.div(p_e.replace(0, np.nan), axis=0)


# ----------------------------------------------------------------------------
# Null baselines
# ----------------------------------------------------------------------------

@dataclass
class BaselineResult:
    observed: float
    null_mean: float
    null_std: float
    null_q95: float
    z: float
    p_value: float           # one-sided: P(null >= observed)
    n_perm: int
    null: np.ndarray

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "null"}
        return d


def _finish(observed: float, null: np.ndarray) -> BaselineResult:
    mu, sd = float(null.mean()), float(null.std(ddof=1)) if len(null) > 1 else 0.0
    z = (observed - mu) / sd if sd > 0 else float("inf") if observed > mu else 0.0
    p = float((np.sum(null >= observed) + 1) / (len(null) + 1))
    return BaselineResult(observed, mu, sd, float(np.quantile(null, 0.95)), float(z), p, len(null), null)


def shuffle_baseline(
    expert: Sequence[int], category: Sequence, stat: Callable[[np.ndarray, np.ndarray], float],
    n_perm: int = 200, seed: int = 0, groups: Sequence | None = None,
) -> BaselineResult:
    """Frequency-preserving permutation baseline.

    Permutes expert labels across tokens, which preserves both the expert
    utilization distribution and the category frequency distribution exactly.
    If ``groups`` is given, permutation is done *within* each group (e.g. within
    each sample or each modality), preserving the per-group expert counts too.
    """
    e = np.asarray(expert); c = np.asarray(category)
    rng = np.random.default_rng(seed)
    obs = stat(e, c)
    null = np.empty(n_perm)
    if groups is None:
        for i in range(n_perm):
            null[i] = stat(rng.permutation(e), c)
    else:
        g = np.asarray(groups)
        idx_by_g = [np.flatnonzero(g == v) for v in np.unique(g)]
        for i in range(n_perm):
            ep = e.copy()
            for idx in idx_by_g:
                ep[idx] = e[rng.permutation(idx)]
            null[i] = stat(ep, c)
    return _finish(obs, null)


def token_type_baseline(
    expert: Sequence[int], category: Sequence, token_id: Sequence[int],
    stat: Callable[[np.ndarray, np.ndarray], float], n_perm: int = 200, seed: int = 0,
) -> BaselineResult:
    """Word-consistent but POS-blind baseline (controls for token identity).

    Because POS is nearly a deterministic function of the word, *any* router
    that routes consistently per word type will show nonzero I(E;POS) even if
    it never "knows" POS.  This baseline draws, for each token type, a single
    random expert from the observed expert marginal, and applies it to every
    occurrence of that type.  Real routing should beat this null if the
    specialization is organized by linguistic category rather than by an
    arbitrary partition of the vocabulary.
    """
    e = np.asarray(expert); c = np.asarray(category); t = np.asarray(token_id)
    rng = np.random.default_rng(seed)
    obs = stat(e, c)
    experts, cnt = np.unique(e, return_counts=True)
    p_e = cnt / cnt.sum()
    types, inv = np.unique(t, return_inverse=True)
    null = np.empty(n_perm)
    for i in range(n_perm):
        draw = rng.choice(experts, size=len(types), p=p_e)
        null[i] = stat(draw[inv], c)
    return _finish(obs, null)


def mi_stat(e: np.ndarray, c: np.ndarray) -> float:
    return mutual_information(contingency(e, c).values)


def nmi_category_stat(e: np.ndarray, c: np.ndarray) -> float:
    return mi_summary(contingency(e, c).values).nmi_category


def bootstrap_ci(
    df: pd.DataFrame, stat: Callable[[pd.DataFrame], float], group_col: str = "sample_id",
    n_boot: int = 200, seed: int = 0, alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Cluster bootstrap over samples (captions): (point, lo, hi)."""
    rng = np.random.default_rng(seed)
    point = stat(df)
    groups = df[group_col].unique()
    parts = {g: sub for g, sub in df.groupby(group_col, sort=False)}
    vals = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.choice(groups, size=len(groups), replace=True)
        vals[i] = stat(pd.concat([parts[g] for g in pick], ignore_index=True))
    return float(point), float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))
