# Compatibility with the team model

The toolkit reads checkpoints of the team repository
[`JHshin6688/nndl_project`](https://github.com/JHshin6688/nndl_project) through
`moe_interp/adapters/nndl_project.py`. It does not modify team code.

## Pinned version

| | |
|---|---|
| submodule path | `external/nndl_project` |
| pinned commit | `1fc7967` (2026-12-11, "readme added") |
| restore with | `git submodule update --init --recursive` (no `--remote`) |

All reported results (`control_results.md`) and the commands in `guide_ko.md`
were run against this commit.

## What the adapter assumes

| Assumption | Where it comes from |
|---|---|
| `runs/<name>/ckpt.pt` is a dict with `model` (state dict) and `args` (training args) | `evalkit.load_model` |
| decoder input = 196 image tokens then caption words; MoE at `args.moe_layer` (0-indexed) | `moe/model.py` |
| MoE layer routes **every** position (image and word) to one of 8 experts, top-1 | `moe/model.py` (v1) |
| router logits / chosen expert are exposed per position by the team forward hook | `evalkit` |
| balance modes `split` and `pooled` | `moe/model.py` lines 37–45 |
| `train.py` accepts `--name --coco --feats --lam --moe-layer --epochs --batch --lr --balance --seed` | `train.py` argparse |

Verified commands for this commit:

```bash
python scripts/export_records.py runs/lam1e-2_s0 --coco <coco> --feats feats --vocab vocab.json --out records
python scripts/run_ablation.py  runs/lam1e-2_s0 --coco <coco> --feats feats --vocab vocab.json --out results/ablation
python scripts/train_control.py --image-condition zero --name zero_lam0.01_s0 --lam 0.01 --seed 0 --coco <coco>
```

A newer checkpoint is not assumed compatible merely because its path matches.

## Known incompatibility: text-only routing (team model v2, Dec 14 plan)

The team is moving to a variant in which image positions bypass the router (one
image FFN, "9th expert") and only word positions are routed.

| Toolkit part | Status on v2 |
|---|---|
| routing export | needs an adapter update: image positions have no expert; the schema validator currently rejects `expert_id < 0`, so image rows must be dropped or the schema extended |
| POS analysis, token-type baseline, quality | apply unchanged on the word rows |
| modality analysis (image-vs-text JSD, shared experts) | **not applicable**; skip rather than manufacture image routes |
| expert disable/swap | applies to text experts; the image FFN is not an expert |
| control training wrapper | applies if `train.py` keeps the same arguments |
| results in `control_results.md` | measured on v1 (all positions routed); do not compare JSD numbers across versions |

Until the adapter is updated, run the toolkit on v2 checkpoints only after
checking that `export_records.py` succeeds and `modality_summary.json` is absent
or ignored.
