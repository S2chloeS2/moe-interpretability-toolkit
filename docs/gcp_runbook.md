# GCP runbook for the control conditions

Mirrors the team setup (README of `external/nndl_project`): one NVIDIA T4,
`n1-standard-8`, 30 GB RAM, ~200 GB disk, PyTorch ≥ 2.5.

```bash
# 1. VM (after the GPU quota "GPUs (all regions)" ≥ 1 is approved)
gcloud compute instances create moe-ctl --zone us-central1-a --machine-type n1-standard-8 \
  --accelerator type=nvidia-tesla-t4,count=1 --maintenance-policy TERMINATE \
  --image-family pytorch-latest-gpu --image-project deeplearning-platform-release \
  --boot-disk-size 200GB
gcloud compute ssh moe-ctl --zone us-central1-a

# 2. code + data
git clone --recurse-submodules https://github.com/<you>/moe-interpretability-toolkit
pip install -r moe-interpretability-toolkit/requirements.txt -e moe-interpretability-toolkit timm
mkdir -p ~/coco && cd ~/coco && wget -c http://images.cocodataset.org/annotations/annotations_trainval2017.zip && unzip -q -o annotations_trainval2017.zip
mkdir -p ~/moe && cd ~/moe
# feats: if the team bucket is not available, regenerate them (identical output: same DINO weights, images sorted by id).
# Needs train2017.zip (18 GB) + val2017.zip (1 GB); CUDA only; ~1 h on a T4 for download + extraction.
cd ~/coco && wget -c http://images.cocodataset.org/zips/val2017.zip http://images.cocodataset.org/zips/train2017.zip && unzip -q -o val2017.zip && unzip -q -o train2017.zip && cd ~/moe
python ~/moe-interpretability-toolkit/external/nndl_project/moe/prepare_features.py --coco ~/coco --out feats
# vocab.json is rebuilt by train.py from the captions if missing, so it is not required.
# (or, when the bucket works:) gsutil -m cp -r gs://<team-bucket>/feats gs://<team-bucket>/vocab.json .

# 3. train (tmux so it survives disconnects; resumable)
tmux new -s ctl
bash ~/moe-interpretability-toolkit/scripts/run_control_all.sh   # real seed 0 + shuffled/zero x 3 seeds (REAL_SEEDS="" to skip real)

# 4. copy results out, then STOP the VM (disk cost remains while it exists)
gsutil -m cp -r runs gs://<team-bucket>/runs_control/
gcloud compute instances stop moe-ctl --zone us-central1-a
```
Cost: ≈ 45 min per run on a T4 (~$0.35/h) → 7 runs ≈ 5.5 h ≈ $2–3 plus disk.

## Checkpoint backup (bucket)

All seven control runs (every-epoch checkpoints, ~7 GB), plus `feats/val.npy`,
`feats/val_ids.json` and `vocab.json`, are backed up to the private bucket
`gs://moe-ctl-runs-lucid-messenger-438220` (asia-southeast1, same region as the VM):

```bash
gcloud storage ls gs://moe-ctl-runs-lucid-messenger-438220/runs/
gcloud storage cp -r gs://moe-ctl-runs-lucid-messenger-438220/runs/zero_lam0.01_s1 data_cache/runs/
gcloud storage cp -r gs://moe-ctl-runs-lucid-messenger-438220/data/* data_cache/   # val feats + vocab
```

The VM's default service account only has `devstorage.read_only`; to upload from the
VM it was stopped, given `--scopes storage-rw,logging-write,monitoring-write`, and
restarted. The VM is kept **stopped** (its 200 GB disk still bills ~$20/month).
