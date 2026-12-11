"""Synthetic routing records for smoke tests and for demonstrating the pipeline.

The generator is explicit about what it fabricates: it draws captions from a
tiny POS-tagged template grammar and routes tokens with a controllable amount
of POS- and modality-dependence.  These records are **not** experimental
results and every output produced from them is labelled ``synthetic``.

Knobs
-----
pos_strength      in [0,1]: probability that a text token is routed to its POS
                  category's "preferred" expert instead of a random one.
modality_strength in [0,1]: probability that an image token goes to one of the
                  image-preferring experts.
collapse          in [0,1]: fraction of text tokens forced to a single expert
                  (mimics the "one expert takes 57% of words" failure mode).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import POS_CATEGORIES, validate_records

# tiny lexicon: word -> POS category (deterministic, so token identity ~ POS)
LEXICON: dict[str, list[str]] = {
    "DET": ["a", "the", "two", "some"],
    "NOUN": ["dog", "cat", "man", "woman", "table", "pizza", "bus", "kite", "beach", "field", "street", "cup"],
    "VERB": ["sits", "rides", "holding", "standing", "eating", "flying", "walks", "lying"],
    "ADJ": ["red", "small", "wooden", "large", "young", "white"],
    "ADV": ["quietly", "together", "outside"],
    "PRON": ["it", "they", "his", "her"],
    "PREP": ["on", "in", "near", "with", "under"],
    "OTHER": ["and", "while", "very"],
}
TEMPLATES = [
    ["DET", "ADJ", "NOUN", "VERB", "PREP", "DET", "NOUN"],
    ["DET", "NOUN", "VERB", "ADV", "PREP", "DET", "ADJ", "NOUN"],
    ["PRON", "VERB", "DET", "NOUN", "OTHER", "DET", "NOUN"],
    ["DET", "NOUN", "OTHER", "DET", "NOUN", "VERB", "PREP", "DET", "NOUN"],
]
SPECIAL = {"<pad>": 0, "<bos>": 1, "<eos>": 2}


def build_vocab() -> list[str]:
    words = sorted({w for ws in LEXICON.values() for w in ws})
    return ["<pad>", "<bos>", "<eos>"] + words


def generate_synthetic_records(
    n_samples: int = 200,
    n_experts: int = 8,
    n_image_tokens: int = 16,
    pos_strength: float = 0.7,
    modality_strength: float = 0.8,
    collapse: float = 0.0,
    model_id: str = "synthetic",
    seed: int = 0,
    lambda_lb: float = 0.0,
    sharpness: float = 4.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    vocab = build_vocab(); stoi = {w: i for i, w in enumerate(vocab)}
    E = n_experts
    # preferred expert per POS; image experts = the first ceil(E/4)
    n_img_exp = max(1, E // 4)
    img_experts = np.arange(n_img_exp)
    txt_experts = np.arange(n_img_exp, E)
    pos_pref = {c: int(txt_experts[i % len(txt_experts)]) for i, c in enumerate(POS_CATEGORIES)}
    collapse_expert = int(txt_experts[0])
    side = int(np.ceil(np.sqrt(n_image_tokens)))

    def probs_for(e: int) -> list[float]:
        logits = rng.normal(0, 1, E); logits[e] += sharpness
        p = np.exp(logits - logits.max()); p /= p.sum()
        return p.round(5).tolist()

    rows = []
    for s in range(n_samples):
        sid = f"syn{s:05d}"
        tmpl = TEMPLATES[rng.integers(len(TEMPLATES))]
        words = [LEXICON[c][rng.integers(len(LEXICON[c]))] for c in tmpl]
        pos_list = list(tmpl)
        seq_tok = ["<bos>"] + words; seq_pos = ["SPECIAL"] + pos_list
        tgt_tok = words + ["<eos>"]; tgt_pos = pos_list + ["SPECIAL"]
        position = 0
        for k in range(n_image_tokens):
            if rng.random() < modality_strength:
                e = int(rng.choice(img_experts))
            else:
                e = int(rng.integers(E))
            rows.append(dict(sample_id=sid, model_id=model_id, seed=seed, lambda_lb=lambda_lb, position=position,
                             token_id=-1, token_text="", modality="image", word_index=-1, pos="IMAGE",
                             target_token_id=-1, target_token_text="", target_pos="NONE",
                             expert_id=e, router_probs=probs_for(e), patch_row=k // side, patch_col=k % side,
                             loss=float("nan")))
            position += 1
        for j, (tok, pc, tt, tp) in enumerate(zip(seq_tok, seq_pos, tgt_tok, tgt_pos)):
            if rng.random() < collapse:
                e = collapse_expert
            elif pc != "SPECIAL" and rng.random() < pos_strength:
                e = pos_pref[pc]
            else:
                e = int(rng.choice(txt_experts)) if rng.random() < modality_strength else int(rng.integers(E))
            # a fake loss: nouns are harder than determiners, plus noise
            base = {"NOUN": 3.5, "VERB": 3.0, "ADJ": 3.2, "ADV": 3.4, "PRON": 2.5, "DET": 1.0, "PREP": 1.5, "OTHER": 2.0, "SPECIAL": 0.5}
            loss = max(0.05, rng.normal(base[tp], 0.5))
            rows.append(dict(sample_id=sid, model_id=model_id, seed=seed, lambda_lb=lambda_lb, position=position,
                             token_id=stoi[tok], token_text=tok, modality="text",
                             word_index=(j - 1) if j > 0 else -1, pos=pc,
                             target_token_id=stoi[tt], target_token_text=tt, target_pos=tp,
                             expert_id=e, router_probs=probs_for(e), patch_row=-1, patch_col=-1, loss=loss))
            position += 1
    return validate_records(pd.DataFrame(rows))


def synthetic_caption_texts(n: int, seed: int = 0) -> list[str]:
    """Plain caption strings from the same grammar (for testing spaCy alignment)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        tmpl = TEMPLATES[rng.integers(len(TEMPLATES))]
        out.append(" ".join(LEXICON[c][rng.integers(len(LEXICON[c]))] for c in tmpl))
    return out
