#!/usr/bin/env bash
# Pull one finished run from the GCP VM and run the full local pipeline on it:
# records (1000 val images) -> linguistic/modality analysis -> disable/swap ablation (300 images).
#   bash scripts/fetch_and_analyze.sh zero_lam0.01_s1 [VM] [ZONE]
# Expects data_cache/{coco,feats,vocab.json} already present (see docs/gcp_runbook.md).
set -euo pipefail
RUN=$1; VM=${2:-moe-ctl-l4}; ZONE=${3:-asia-southeast1-b}
G=${GCLOUD:-$(command -v gcloud || echo /opt/homebrew/share/google-cloud-sdk/bin/gcloud)}
TK="$(cd "$(dirname "$0")/.." && pwd)"; cd "$TK"
[ -f .venv/bin/activate ] && source .venv/bin/activate
mkdir -p "data_cache/runs/$RUN"
if [ ! -f "data_cache/runs/$RUN/ckpt.pt" ]; then
  "$G" compute scp --zone "$ZONE" --tunnel-through-iap --quiet \
    "$VM:~/moe/runs/$RUN/ckpt.pt" "$VM:~/moe/runs/$RUN/log.jsonl" "data_cache/runs/$RUN/" 2>&1 | grep -i error || true
fi
ls -lh "data_cache/runs/$RUN/ckpt.pt"
TAG=$(echo "$RUN" | sed 's/_.*//' | tr a-z A-Z)
python scripts/export_records.py "data_cache/runs/$RUN" --coco data_cache/coco --feats data_cache/feats --vocab data_cache/vocab.json --out results/real/records --n-images 1000 | tail -1
python scripts/run_analysis.py "results/real/records/$RUN.parquet" --out "results/real/analysis_$RUN" --n-perm 200 --tag "$TAG " | tail -1 | cut -c1-200
python scripts/run_ablation.py "data_cache/runs/$RUN" --coco data_cache/coco --feats data_cache/feats --vocab data_cache/vocab.json --out "results/real/ablation_$RUN" --n-images 300 | tail -1 | cut -c1-200
echo "DONE $RUN"
