#!/usr/bin/env bash
# One-shot bootstrap for a fresh GCP Deep Learning VM (pytorch image, NVIDIA driver installed):
# code -> COCO -> DINO feats -> all control runs. Idempotent: re-run to resume after a disconnect.
#   tmux new -s ctl 'bash vm_bootstrap.sh'      (or run inside an existing tmux)
set -euo pipefail
REPO=${REPO:-https://github.com/S2chloeS2/moe-interpretability-toolkit}
TK=$HOME/moe-interpretability-toolkit
WORK=$HOME/moe
COCO=$HOME/coco

echo "== GPU"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "== code"
if [ -d "$TK/.git" ]; then git -C "$TK" pull -q && git -C "$TK" submodule update --init -q; else git clone -q --recurse-submodules "$REPO" "$TK"; fi
python3 -c "import timm" 2>/dev/null || pip install -q timm
command -v unzip >/dev/null || sudo apt-get install -y -q unzip >/dev/null

echo "== COCO (annotations + images)"
mkdir -p "$COCO" && cd "$COCO"
for z in annotations/annotations_trainval2017 zips/val2017 zips/train2017; do
  f=$(basename $z).zip
  [ -f ".$f.done" ] || { wget -c -q "http://images.cocodataset.org/$z.zip" && unzip -q -o "$f" && touch ".$f.done" && rm -f "$f"; }
done
ls "$COCO/annotations/captions_train2017.json" >/dev/null

echo "== features"
mkdir -p "$WORK" && cd "$WORK"
[ -f feats/train.npy ] && [ -f feats/train_ids.json ] || python3 "$TK/external/nndl_project/moe/prepare_features.py" --coco "$COCO" --out feats

echo "== training (real seed 0 + shuffled/zero x 3 seeds)"
COCO="$COCO" bash "$TK/scripts/run_control_all.sh"
echo "== BOOTSTRAP DONE"; ls runs
