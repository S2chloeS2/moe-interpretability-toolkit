"""Adapter for the team model (``JHshin6688/nndl_project``, vendored as a git
submodule at ``external/nndl_project``).

What it does
------------
* loads a trained run (``runs/<name>/ckpt.pt``) with the team's own
  ``evalkit.load_model`` (which installs the scoped-intervention forward);
* runs teacher-forced evaluation over val2017 captions and exports one routing
  record per decoder position in the toolkit schema, with spaCy POS tags
  aligned to the team's word-level tokenizer via character offsets;
* exposes the team's intervention hooks (``_iv``) through the
  ``InterventionCapable`` protocol, so the ablation analysis works unchanged.

Nothing in the team repository is modified.  The team's token layout is
``[196 image] [bos w1 .. wn]`` as decoder input and ``[w1 .. wn eos]`` as
targets, so the last word position carries the EOS target.
"""
from __future__ import annotations

import json
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..data.pos import Word, align_spans_to_words, tag_words_batch, annotate_sequence
from ..data.schema import validate_records

DEFAULT_CODE_DIR = Path(__file__).resolve().parents[2] / "external" / "nndl_project" / "moe"
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")   # identical to the team's data.tokenize


def import_team_code(code_dir: str | Path = DEFAULT_CODE_DIR):
    """Make the team's ``data``, ``model``, ``evalkit`` importable (they are flat modules)."""
    code_dir = str(Path(code_dir).resolve())
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    import data as team_data          # noqa: F401
    import model as team_model        # noqa: F401
    import evalkit as team_evalkit    # noqa: F401
    return team_data, team_model, team_evalkit


def token_spans_lower(caption: str, max_words: int) -> tuple[list[str], list[tuple[int, int]]]:
    """Word tokens + char spans, reproducing ``data.tokenize`` on the lowercased caption.

    ``str.lower()`` preserves offsets for ASCII captions, so spans index into the
    original-cased caption as well (which is what spaCy sees)."""
    low = caption.lower()
    toks, spans = [], []
    for m in _TOKEN_RE.finditer(low):
        toks.append(m.group(0)); spans.append((m.start(), m.end()))
        if len(toks) >= max_words:
            break
    return toks, spans


class NNDLProjectAdapter:
    """Routing records + interventions for one trained team run."""

    def __init__(
        self,
        run_dir: str | Path,
        coco_dir: str | Path,
        feats_dir: str | Path,
        vocab_path: str | Path | None = None,
        code_dir: str | Path = DEFAULT_CODE_DIR,
        device: str | None = None,
        n_images: int | None = 1000,
        model_id: str | None = None,
        batch_size: int = 128,
        nlp=None,
        image_condition: str = "auto",
    ):
        """image_condition: what the decoder sees at image positions during analysis.
        "real" = the image's own DINO features; "zero" = zeros (for runs trained with
        --image-condition zero); "shuffled" = a fixed derangement of the val images (for
        shuffled-trained runs); "auto" = pick from the run-dir name (zero_* / shuf_*, else real).
        Analysing a control run with the condition it was trained under keeps the comparison fair."""
        self.data_mod, self.model_mod, self.K = import_team_code(code_dir)
        self.run_dir = Path(run_dir); self.coco_dir = Path(coco_dir); self.feats_dir = Path(feats_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        vocab_path = Path(vocab_path) if vocab_path else self.run_dir.parent.parent / "vocab.json"
        if not vocab_path.exists():
            raise FileNotFoundError(f"vocab.json not found at {vocab_path}; pass vocab_path=")
        self.vocab: list[str] = json.load(open(vocab_path))
        self.stoi = {w: i for i, w in enumerate(self.vocab)}
        self.model, self.args = self.K.load_model(str(self.run_dir), len(self.vocab), self.device)
        if self.model.moe is None:
            raise ValueError("this run is a dense baseline (no MoE layer)")
        self.model_id = model_id or self.run_dir.name
        self.seed = int(self.args.get("seed", 0)); self.lambda_lb = float(self.args.get("lam", 0.0))
        self.n_img = self.model_mod.N_IMG
        self.max_words = self.data_mod.MAX_WORDS
        self.batch_size = batch_size
        self.nlp = nlp
        if image_condition == "auto":
            n = self.run_dir.name.lower()
            image_condition = "zero" if n.startswith("zero") else "shuffled" if n.startswith("shuf") else "real"
        if image_condition not in ("real", "zero", "shuffled"):
            raise ValueError(f"image_condition must be real|zero|shuffled|auto, got {image_condition!r}")
        self.image_condition = image_condition
        self._load_val(n_images)
        self._perm = None
        if image_condition == "shuffled":   # fixed derangement over the val images actually used
            img_rows = sorted({s[0] for s in self.samples})
            rng = np.random.default_rng(self.seed + 12345)
            perm = rng.permutation(len(img_rows))
            while (perm == np.arange(len(img_rows))).any():
                perm = rng.permutation(len(img_rows))
            self._perm = {img_rows[i]: img_rows[perm[i]] for i in range(len(img_rows))}

    # ------------------------------------------------------------------ data
    def _load_val(self, n_images: int | None):
        D = self.data_mod
        ids = json.load(open(self.feats_dir / "val_ids.json"))
        ann = json.load(open(self.coco_dir / "annotations" / "captions_val2017.json"))
        raw: dict[int, list[str]] = {}
        for c in ann["annotations"]:
            raw.setdefault(c["image_id"], []).append(c["caption"])
        self.feats = np.load(self.feats_dir / "val.npy", mmap_mode="r")
        rows = range(len(ids)) if n_images is None else range(min(n_images, len(ids)))
        samples = []   # (row, image_id, caption_text, tokens, spans)
        for r in rows:
            for cap in raw.get(ids[r], []):
                toks, spans = token_spans_lower(cap, self.max_words)
                if toks:
                    samples.append((r, ids[r], cap, toks, spans))
        self.samples = samples
        # spaCy on the original-cased captions, batched
        words_per_cap = tag_words_batch([s[2] for s in samples], self.nlp)
        self.annotations = []
        for (r, iid, cap, toks, spans), words in zip(samples, words_per_cap):
            tid = [self.stoi.get(t, D.UNK) for t in toks]
            self.annotations.append(annotate_sequence(
                cap, tid, toks, spans, n_image_tokens=self.n_img, patch_grid=(14, 14),
                bos_id=D.BOS, eos_id=None, target_eos_id=D.EOS, words=words))

    def _batches(self) -> Iterator[tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor]]:
        D = self.data_mod
        for s in range(0, len(self.samples), self.batch_size):
            idx = list(range(s, min(s + self.batch_size, len(self.samples))))
            toks = [[D.BOS] + [self.stoi.get(t, D.UNK) for t in self.samples[i][3]] + [D.EOS] for i in idx]
            n = max(len(t) for t in toks)
            t = torch.full((len(idx), n), D.PAD, dtype=torch.long)
            for k, tk in enumerate(toks):
                t[k, :len(tk)] = torch.tensor(tk)
            rows = [self.samples[i][0] for i in idx]
            if self._perm is not None:
                rows = [self._perm[r] for r in rows]
            f = torch.from_numpy(np.ascontiguousarray(self.feats[rows])).to(self.device).float()
            if self.image_condition == "zero":
                f = torch.zeros_like(f)
            yield idx, f, t[:, :-1].to(self.device), t[:, 1:].to(self.device)

    # ------------------------------------------------------------------ records
    @torch.no_grad()
    def routing_records(self, iv: dict | None = None, include_probs: bool = True) -> pd.DataFrame:
        """One record per decoder position (image + text) with per-position loss.

        ``iv`` is a team-style intervention dict applied during the pass; router
        decisions are recorded from the *same* pass (the team's forward keeps the
        original routing when swapping/zeroing, so expert_id is the original one).
        """
        D = self.data_mod
        self.model.eval()
        rows: list[dict] = []
        for idx, f, inp, tgt in self._batches():
            self.model.moe._iv = iv
            logits = self.model(f, inp)
            nll = F.cross_entropy(logits.float().flatten(0, 1), tgt.flatten(), ignore_index=D.PAD,
                                  reduction="none").view_as(tgt).cpu().numpy()
            route = self.model.moe.route.cpu().numpy()                     # (B, 196+T)
            probs = self.model.moe.probs.float().cpu().numpy() if include_probs else None
            for k, i in enumerate(idx):
                a = self.annotations[i]
                n_text = len(a) - self.n_img
                sid = f"{self.samples[i][1]}_{i}"
                for p in range(len(a)):
                    rp = probs[k, p].round(5).tolist() if include_probs else []
                    rows.append(dict(
                        sample_id=sid, model_id=self.model_id, seed=self.seed, lambda_lb=self.lambda_lb,
                        position=p, token_id=a.token_id[p], token_text=a.token_text[p], modality=a.modality[p],
                        word_index=a.word_index[p], pos=a.pos[p], target_token_id=a.target_token_id[p],
                        target_token_text=a.target_token_text[p], target_pos=a.target_pos[p],
                        expert_id=int(route[k, p]), router_probs=rp, patch_row=a.patch_row[p], patch_col=a.patch_col[p],
                        loss=float(nll[k, p - self.n_img]) if p >= self.n_img and (p - self.n_img) < n_text else float("nan"),
                    ))
        self.model.moe._iv = None
        return validate_records(pd.DataFrame(rows))

    # ------------------------------------------------------------------ interventions (InterventionCapable)
    @contextmanager
    def expert_disabled(self, expert_id: int, modality: str | None = None):
        prev = self.model.moe._iv
        self.model.moe._iv = {"scope": _scope(modality), "zero_expert": int(expert_id)}
        try:
            yield
        finally:
            self.model.moe._iv = prev

    @contextmanager
    def expert_swapped(self, src: int, dst: int, modality: str | None = None):
        prev = self.model.moe._iv
        self.model.moe._iv = {"scope": _scope(modality), "swap": (int(src), int(dst))}
        try:
            yield
        finally:
            self.model.moe._iv = prev

    def per_token_loss(self) -> pd.DataFrame:
        return self.routing_records(iv=self.model.moe._iv, include_probs=False)


def _scope(modality: str | None) -> str | None:
    if modality is None:
        return None
    return {"image": "image", "text": "word", "word": "word"}[modality]
