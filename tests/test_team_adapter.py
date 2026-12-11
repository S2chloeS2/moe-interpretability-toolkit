"""Adapter, ablation and control-training tests on a fake COCO (CPU, random weights)."""
import json
import subprocess, sys, os
from pathlib import Path

import numpy as np
import pytest
import torch

from moe_interp.adapters.nndl_project import NNDLProjectAdapter, import_team_code
from moe_interp.analysis.ablation import run_ablation
from moe_interp.analysis.linguistic import analyze_linguistic

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def adapter(fake_coco):
    return NNDLProjectAdapter(fake_coco["run"], fake_coco["coco"], fake_coco["feats"], fake_coco["vocab"], device="cpu", n_images=None)


def test_records_layout(adapter, fake_coco):
    df = adapter.routing_records()
    n_img = adapter.n_img
    per_sample = df.groupby("sample_id").size()
    assert len(per_sample) == fake_coco["n_captions"]
    img = df[df.modality == "image"]; txt = df[df.modality == "text"]
    assert (img.groupby("sample_id").size() == n_img).all()
    assert img["loss"].isna().all() and txt["loss"].notna().all()
    assert set(img["target_pos"]) == {"NONE"} and set(img["pos"]) == {"IMAGE"}
    assert (img["patch_row"].max(), img["patch_col"].max()) == (13, 13)
    first = txt.sort_values(["sample_id", "position"]).groupby("sample_id").first()
    last = txt.sort_values(["sample_id", "position"]).groupby("sample_id").last()
    assert (first["token_text"] == "<bos>").all() and (last["target_token_text"] == "<eos>").all()
    assert (txt["position"] >= n_img).all()
    assert df["router_probs"].apply(len).eq(8).all()
    assert np.allclose(np.array(df["router_probs"].tolist()).sum(1), 1.0, atol=1e-3)
    assert (np.array(df["router_probs"].tolist()).argmax(1) == df["expert_id"].to_numpy()).all()
    assert "NOUN" in set(txt["pos"]) and "DET" in set(txt["pos"])


def test_loss_matches_team_nll(adapter):
    """Per-token losses from the adapter average to the team's own NLL computation."""
    D, Mm, K = adapter.data_mod, adapter.model_mod, adapter.K
    df = adapter.routing_records()
    ours = df[df.modality == "text"]["loss"].mean()
    tot, n = 0.0, 0
    with torch.no_grad():
        for idx, f, inp, tgt in adapter._batches():
            logits = adapter.model(f, inp)
            tot += torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), tgt.flatten(), ignore_index=D.PAD, reduction="sum").item()
            n += (tgt != D.PAD).sum().item()
    assert abs(ours - tot / n) < 1e-4


def test_interventions_change_loss_not_routing(adapter):
    base = adapter.routing_records()
    e = int(base[base.modality == "text"]["expert_id"].mode()[0])
    with adapter.expert_disabled(e, modality="text"):
        dis = adapter.per_token_loss()
    assert (dis["expert_id"].to_numpy() == base["expert_id"].to_numpy()).all()
    routed = (base.modality == "text") & (base.expert_id == e)
    assert not np.allclose(dis.loc[routed, "loss"], base.loc[routed, "loss"])
    with adapter.expert_disabled(e, modality="image"):
        dis_img = adapter.per_token_loss()
    assert adapter.model.moe._iv is None                       # context restored
    assert np.isfinite(dis_img["loss"].dropna()).all()


def test_ablation_small(adapter):
    res = run_ablation(adapter, modality="text", min_share=0.0, swap=True, verbose=False)
    assert len(res.active_experts) >= 2
    assert res.delta_disable_pos.shape[0] == 8
    assert np.isfinite(res.delta_disable[res.active_experts]).all()
    sw = res.delta_swap.loc[res.active_experts, res.active_experts]
    assert np.isnan(np.diag(sw.values)).all()
    assert res.summary["n_positions"] > 0 and "S" in res.summary


def test_control_training_runs(tmp_path, fake_coco):
    """train_control.py trains 1 epoch under 'shuffled' and 'zero' on the fake COCO (team's own train.py)."""
    team_data, _, _ = import_team_code()
    root = tmp_path
    (root / "coco/annotations").mkdir(parents=True); (root / "feats").mkdir()
    rng = np.random.default_rng(0)
    n_dev = 8; n = n_dev + 40
    words = "a dog cat on the red sofa man riding horse".split()
    for split, m in (("train", n), ("val", 6)):
        anns = [{"image_id": i, "caption": " ".join(rng.choice(words, rng.integers(4, 9)))} for i in range(m)]
        json.dump({"annotations": anns}, open(root / f"coco/annotations/captions_{split}2017.json", "w"))
        json.dump(list(range(m)), open(root / f"feats/{split}_ids.json", "w"))
        np.save(root / f"feats/{split}.npy", rng.standard_normal((m, 196, 384)).astype(np.float16))
    env = dict(os.environ, MOE_INTERP_N_DEV=str(n_dev))
    for cond in ("shuffled", "zero"):
        cmd = [sys.executable, str(ROOT / "scripts/train_control.py"), "--image-condition", cond, "--seed", "0",
               "--coco", str(root / "coco"), "--feats", str(root / "feats"), "--name", f"ctl_{cond}",
               "--moe-layer", "1", "--epochs", "1", "--batch", "16", "--lam", "0.01"]
        r = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        assert (root / "runs" / f"ctl_{cond}" / "ckpt.pt").exists()
        assert (root / "runs" / f"ctl_{cond}" / "ckpt_ep1.pt").exists()   # per-epoch copy kept
        assert f"image condition = {cond}" in r.stdout
        log = [json.loads(l) for l in open(root / "runs" / f"ctl_{cond}" / "log.jsonl")]
        assert np.isfinite(log[-1]["dev_nll"])


def test_image_condition_zero_and_shuffled(adapter, fake_coco):
    """Control runs are analysed under the condition they were trained with: zero features or a
    fixed derangement of the val images. Text routing must change relative to real features."""
    kw = dict(device="cpu", n_images=None)
    base = adapter.routing_records(include_probs=False)
    zero = NNDLProjectAdapter(fake_coco["run"], fake_coco["coco"], fake_coco["feats"], fake_coco["vocab"],
                              image_condition="zero", **kw)
    shuf = NNDLProjectAdapter(fake_coco["run"], fake_coco["coco"], fake_coco["feats"], fake_coco["vocab"],
                              image_condition="shuffled", **kw)
    assert zero.image_condition == "zero" and shuf.image_condition == "shuffled"
    assert all(k != v for k, v in shuf._perm.items())          # a derangement: no image keeps its own features
    z = zero.routing_records(include_probs=False); s = shuf.routing_records(include_probs=False)
    assert len(z) == len(base) == len(s)
    txt = base["modality"] == "text"
    assert (z.loc[txt, "loss"].values != base.loc[txt, "loss"].values).any()
    assert (s.loc[txt, "loss"].values != base.loc[txt, "loss"].values).any()
    assert adapter.image_condition == "real"                     # auto on a non-control run name
