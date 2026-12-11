#!/usr/bin/env python3
"""Train the team captioner under a *control image condition* without editing the team code.

    python scripts/train_control.py --image-condition shuffled --name shuf_lam1e-2_s0 --lam 0.01 --seed 0 [team train.py args...]

Conditions
----------
real      : unchanged (identical to the team's train.py; use theirs instead)
shuffled  : every caption is paired with the DINO features of a *different* image
            (a fixed derangement of the training images, so the image is realistic
            but uninformative about the caption)
zero      : image features are replaced by zeros (the model becomes a caption
            language model with 196 constant prefix tokens)

Everything else (architecture, data, optimizer, schedule, seeds, balance loss)
is the team's code, imported from external/nndl_project/moe.  Evaluation on
dev/val uses the *same* condition so the dev NLL is comparable within a
condition; cross-condition caption quality is expected to differ (that is the
point) and must be reported alongside specialization metrics.

Run from the team's working directory layout (a folder containing feats/, and
with --coco pointing at COCO), exactly like the team's train.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TEAM = ROOT / "external" / "nndl_project" / "moe"


def patch_split(data_mod, condition: str, seed: int):
    """Monkeypatch data.Split.batch to shuffle or zero image features."""
    orig_batch = data_mod.Split.batch

    def batch(self, idx, device):
        f, inp, tgt = orig_batch(self, idx, device)
        if condition == "zero":
            f = torch.zeros_like(f)
        elif condition == "shuffled":
            if not hasattr(self, "_derange"):
                n = len(self.rows)
                rng = np.random.default_rng(seed + 12345)
                perm = rng.permutation(n)
                fixed = perm == np.arange(n)
                if fixed.any():                       # fix fixed points by rotating them
                    perm[fixed] = np.roll(perm[fixed], 1) if fixed.sum() > 1 else perm[(np.flatnonzero(fixed)[0] + 1) % n]
                self._derange = perm
            other = self.rows[self._derange[np.asarray(idx)]]
            f = torch.from_numpy(self.feats[other]).to(device).float()
        return f, inp, tgt

    data_mod.Split.batch = batch


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--image-condition", choices=["real", "shuffled", "zero"], required=True)
    ap.add_argument("--team-code", default=str(TEAM))
    ap.add_argument("--seed", type=int, default=0)
    a, rest = ap.parse_known_args()
    sys.path.insert(0, a.team_code)
    import data as team_data
    import train as team_train
    import os
    if os.environ.get("MOE_INTERP_N_DEV"):              # tests only: shrink the team's dev hold-out
        team_data.N_DEV = int(os.environ["MOE_INTERP_N_DEV"])
    if a.image_condition != "real":
        patch_split(team_data, a.image_condition, a.seed)
    sys.argv = [sys.argv[0], "--seed", str(a.seed)] + rest
    keep_epoch_checkpoints(team_train)
    print(f"[train_control] image condition = {a.image_condition}", flush=True)
    team_train.main()


def keep_epoch_checkpoints(team_train):
    """The team's train.py overwrites runs/<name>/ckpt.pt after every epoch. Also keep a copy
    per epoch (ckpt_ep{N}.pt) so conditions can later be compared at matched caption loss."""
    import torch
    real_save = torch.save

    def save(obj, path, *args, **kwargs):
        real_save(obj, path, *args, **kwargs)
        if isinstance(obj, dict) and "epoch" in obj and str(path).endswith("ckpt.pt"):
            real_save(obj, str(path)[: -len("ckpt.pt")] + f"ckpt_ep{obj['epoch']}.pt", *args, **kwargs)

    team_train.torch.save = save


if __name__ == "__main__":
    main()
