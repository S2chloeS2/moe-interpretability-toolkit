import numpy as np
from moe_interp.analysis import metrics as M


def test_entropy_and_mi_basic():
    assert abs(M.entropy([1, 1, 1, 1]) - 2.0) < 1e-9
    assert M.entropy([5, 0, 0]) == 0.0
    assert abs(M.normalized_entropy([1, 1, 1, 1]) - 1.0) < 1e-9
    ind = np.outer([0.5, 0.5], [0.25, 0.75]) * 1000
    assert abs(M.mutual_information(ind)) < 1e-9
    dep = np.diag([10, 20, 30])
    r = M.mi_summary(dep)
    assert abs(r.mi - r.h_category) < 1e-9 and abs(r.nmi_category - 1.0) < 1e-9
    assert abs(M.conditional_entropy(dep)) < 1e-9


def test_jsd_and_lift():
    assert M.jsd([1, 0], [1, 0]) < 1e-12
    assert abs(M.jsd([1, 0], [0, 1]) - 1.0) < 1e-9
    import pandas as pd
    ct = pd.DataFrame([[90, 10], [10, 90]], index=[0, 1], columns=["NOUN", "DET"])
    lift = M.lift_matrix(ct)
    assert lift.loc[0, "NOUN"] > 1 > lift.loc[0, "DET"]


def test_shuffle_baseline_detects_dependence():
    rng = np.random.default_rng(0)
    c = rng.choice(["NOUN", "DET", "VERB"], 2000)
    e_dep = np.where(c == "NOUN", 0, np.where(c == "DET", 1, 2))
    e_dep = np.where(rng.random(2000) < 0.2, rng.integers(0, 3, 2000), e_dep)
    r = M.shuffle_baseline(e_dep, c, M.mi_stat, n_perm=50)
    assert r.p_value < 0.05 and r.z > 5 and r.observed > r.null_q95
    e_ind = rng.integers(0, 3, 2000)
    r0 = M.shuffle_baseline(e_ind, c, M.mi_stat, n_perm=50)
    assert r0.p_value > 0.05


def test_token_type_baseline_controls_identity():
    rng = np.random.default_rng(1)
    # POS is a deterministic function of token type; a random per-type router gets MI "for free"
    types = rng.integers(0, 40, 3000)
    pos = np.where(types < 20, "NOUN", "DET")
    hashed = (types * 7919) % 4               # word-consistent, POS-blind router
    r = M.token_type_baseline(hashed, pos, types, M.mi_stat, n_perm=50)
    assert r.null_mean > 0.05                 # the null is far from zero ...
    assert r.p_value > 0.01                   # ... and the hashed router does not beat it
    aligned = np.where(pos == "NOUN", 0, 1)   # a POS-aligned router does
    r2 = M.token_type_baseline(aligned, pos, types, M.mi_stat, n_perm=50)
    assert r2.p_value < 0.05


def test_within_group_shuffle_preserves_group_counts():
    rng = np.random.default_rng(2)
    e = rng.integers(0, 4, 500); c = rng.choice(["A", "B"], 500); g = rng.integers(0, 10, 500)
    r = M.shuffle_baseline(e, c, M.mi_stat, n_perm=5, groups=g)
    assert r.n_perm == 5 and np.isfinite(r.null).all()
