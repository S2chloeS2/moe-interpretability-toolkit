#!/usr/bin/env bash
# Control conditions x 3 seeds, same hyper-parameters as the team's run_all.sh (MoE layer 1, split balance).
# Also trains one `real` run (REAL_SEEDS, default 0) so real/shuffled/zero can be compared
# without waiting for the team's checkpoints. Set REAL_SEEDS="" to skip it.
# Run from the team working dir (feats/, vocab.json). Re-running resumes unfinished runs.
set -o pipefail
TK="$(cd "$(dirname "$0")/.." && pwd)"
LAM=${LAM:-0.01}
REAL_SEEDS=${REAL_SEEDS-0}
COCO=${COCO:-$HOME/coco}
mkdir -p logs
run() { name=$1; shift
  python3 "$TK/scripts/train_control.py" "$@" --name "$name" --coco "$COCO" 2>&1 | tee -a "logs/$name.log" \
    || echo "FAILED $name" | tee -a logs/failed.txt; }
for S in $REAL_SEEDS; do
  run real_lam${LAM}_s$S --image-condition real     --seed $S --moe-layer 1 --lam $LAM
done
for S in 0 1 2; do
  run shuf_lam${LAM}_s$S --image-condition shuffled --seed $S --moe-layer 1 --lam $LAM
  run zero_lam${LAM}_s$S --image-condition zero     --seed $S --moe-layer 1 --lam $LAM
done
echo ALL DONE
