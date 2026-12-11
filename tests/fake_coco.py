"""Build a tiny fake COCO + features + random-weight team checkpoint for CPU tests.

Mirrors the team's smoke_test_eval.py so the adapter is exercised on the same
token layout the real evaluation uses.  Everything here is random: no result
from it is an experimental finding.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from moe_interp.adapters.nndl_project import import_team_code

CAPTIONS = [
    "A {n} sitting on the sofa near a table.",
    "Two {n}s are playing with a red ball outside.",
    "The small {n} quietly eats pizza in the kitchen.",
    "A young {n} rides a bicycle down the street.",
    "Some {n}s standing under a large umbrella.",
]
NOUNS = ["dog", "cat", "man", "woman", "child", "horse"]


def build(root: Path, n_images: int = 24, caps_per_image: int = 3, seed: int = 0, moe_layer: int = 1,
          lam: float = 0.01, run_name: str = "fake_lam1e-2_s0") -> dict:
    team_data, team_model, _ = import_team_code()
    rng = np.random.default_rng(seed)
    root = Path(root)
    (root / "coco/annotations").mkdir(parents=True, exist_ok=True)
    (root / "feats").mkdir(exist_ok=True)
    (root / "runs" / run_name).mkdir(parents=True, exist_ok=True)
    imgs, cap_anns = [], []
    for i in range(n_images):
        iid = 1000 + i
        imgs.append({"id": iid, "file_name": f"{iid}.jpg", "height": 48, "width": 64})
        for _ in range(caps_per_image):
            cap = CAPTIONS[rng.integers(len(CAPTIONS))].format(n=NOUNS[rng.integers(len(NOUNS))])
            cap_anns.append({"image_id": iid, "id": len(cap_anns), "caption": cap})
    json.dump({"images": imgs, "annotations": cap_anns}, open(root / "coco/annotations/captions_val2017.json", "w"))
    json.dump([im["id"] for im in imgs], open(root / "feats/val_ids.json", "w"))
    np.save(root / "feats/val.npy", rng.standard_normal((n_images, 196, 384)).astype(np.float16))
    words = sorted({w for c in cap_anns for w in team_data.tokenize(c["caption"])})
    vocab = ["<pad>", "<bos>", "<eos>", "<unk>"] + words
    json.dump(vocab, open(root / "vocab.json", "w"))
    torch.manual_seed(seed)
    m = team_model.Captioner(len(vocab), moe_layer=moe_layer)
    torch.save({"model": m.state_dict(), "args": {"moe_layer": moe_layer, "lam": lam, "seed": seed, "name": run_name}},
               root / "runs" / run_name / "ckpt.pt")
    return {"coco": root / "coco", "feats": root / "feats", "vocab": root / "vocab.json",
            "run": root / "runs" / run_name, "n_captions": len(cap_anns)}
