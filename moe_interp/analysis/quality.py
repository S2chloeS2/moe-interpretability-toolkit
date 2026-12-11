"""Language-quality evaluation: cross-entropy, perplexity, per-POS loss, BLEU-4.

Caption quality must be reported next to every specialization metric so that
"more specialized" is never confused with "worse model".  CE/PPL/per-POS loss
come straight from the routing records (teacher-forced).  BLEU-4 needs
generated captions; ``corpus_bleu4`` is a dependency-free implementation
(smoothing: none, as in pycocoevalcap).  CIDEr is left to the team's
``eval_models.py`` (pycocoevalcap) to avoid a Java dependency here.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

import numpy as np
import pandas as pd

from ..data.schema import POS_CATEGORIES


def teacher_forced_quality(df: pd.DataFrame, categories=POS_CATEGORIES) -> dict:
    t = df[(df["modality"] == "text") & df["loss"].notna()]
    ce = float(t["loss"].mean()) if len(t) else float("nan")
    by_pos = t.groupby("target_pos")["loss"].agg(["mean", "count"])
    by_pos = by_pos.reindex(list(categories) + ["SPECIAL"])
    return {
        "n_text_positions": int(len(t)),
        "cross_entropy_nats": ce,
        "perplexity": float(math.exp(ce)) if np.isfinite(ce) else float("nan"),
        "loss_by_target_pos": {c: (None if np.isnan(r["mean"]) else float(r["mean"])) for c, r in by_pos.iterrows()},
        "n_by_target_pos": {c: int(0 if np.isnan(r["count"]) else r["count"]) for c, r in by_pos.iterrows()},
    }


def _ngrams(toks: Sequence[str], n: int) -> Counter:
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def corpus_bleu4(hyps: Sequence[Sequence[str]], refs: Sequence[Sequence[Sequence[str]]]) -> dict:
    """Corpus-level BLEU-1..4 with brevity penalty (closest ref length)."""
    clip = np.zeros(4); tot = np.zeros(4); hyp_len = ref_len = 0
    for h, rs in zip(hyps, refs):
        hyp_len += len(h)
        ref_len += min((abs(len(r) - len(h)), len(r)) for r in rs)[1] if rs else 0
        for n in range(1, 5):
            hc = _ngrams(h, n)
            if not hc:
                continue
            mx = Counter()
            for r in rs:
                for g, c in _ngrams(r, n).items():
                    mx[g] = max(mx[g], c)
            clip[n - 1] += sum(min(c, mx[g]) for g, c in hc.items())
            tot[n - 1] += sum(hc.values())
    p = np.where(tot > 0, clip / np.maximum(tot, 1), 0.0)
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / max(hyp_len, 1))
    out = {}
    for n in range(1, 5):
        if (p[:n] > 0).all():
            out[f"bleu{n}"] = float(bp * math.exp(np.mean(np.log(p[:n]))))
        else:
            out[f"bleu{n}"] = 0.0
    out["brevity_penalty"] = bp; out["hyp_len"] = hyp_len; out["ref_len"] = ref_len
    return out
