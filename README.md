# MoE Interpretability Toolkit

Linguistic and functional expert-specialization analysis for vision-language
Mixture-of-Experts models. Built for the COMS 4776 project
*"Do MoE Experts Divide Roles on Image Tokens?"* as the language-side companion
to the team model in [`JHshin6688/nndl_project`](https://github.com/JHshin6688/nndl_project)
(vendored as a submodule under `external/`).

**Research question this toolkit addresses.** The model is trained only to produce
captions, so any expert specialization is measured *under language supervision*.
Does the division of labor track linguistic categories, is it functional (does it
matter when you intervene), and does it survive when the image carries no
information? The last question is answered by the **control conditions**
(shuffled-image, zero-image) trained with `scripts/train_control.py`.

> Nothing here claims causation from association. Routing/POS mutual information
> is descriptive; the ablation experiment tests function; only the control
> trainings speak to whether *language alone* produces the specialization.

## Results: the control experiment (Dec 2026)

Seven runs of the team recipe trained from scratch on one L4 (`scripts/run_control_all.sh`):
`real` (true DINO features, seed 0), `shuffled` (features of a different image, seeds 0-2),
`zero` (all-zero features, seeds 0-2). Each is evaluated under its own condition on 1,000
COCO val images; seeds are aggregated with `scripts/aggregate_conditions.py`.
Full table, Welch tests and caveats: [`docs/control_results.md`](docs/control_results.md).

| metric (mean over seeds) | real (n=1) | shuffled (n=3) | zero (n=3) | shuffled vs zero |
|---|---|---|---|---|
| val perplexity | 8.5 | 14.0 | 13.9 | |
| z of I(expert; **input** POS) vs token-type baseline | 8.6 | 10.8 | 10.3 | p = 0.78 |
| z of I(expert; **target** POS) vs token-type baseline | 2.6 | 0.7 | 3.8 | **p = 0.02** |
| image-vs-text routing JSD (bits) | 0.018 | 0.005 | 0.017 | p = 0.27 |
| ablation score S (all runs reliable) | 4.95 | 4.98 | 4.71 | p = 0.50 |

![control conditions, one dot per seed](docs/figures/conditions_by_seed.png)

1. **Expert specialization by POS does not come from the image.** The router aligns with
   the input token's POS far above the token-type baseline in every condition, including
   with no image at all. The division of labor is on the language side.
2. **No image-vs-text expert split in any condition**: image and text positions use the same
   experts (7-8 of 8 shared, JSD < 0.03 bits).
3. **The only condition-dependent effect is alignment with the *next* token's POS**: present
   without images, gone with mismatched images, intermediate with real ones.
4. Images matter for the task (PPL 8.5 vs 14) but not for the routing structure (entropy,
   balance and ablation cost are the same across conditions).

`real` has one seed, so contrasts against it are trends; the two controls have three seeds each.

## What is in the box

| Module | Experiment | What it computes |
|---|---|---|
| `moe_interp/data/schema.py` | — | Standard routing-record schema; CSV / JSONL / Parquet I/O; validation |
| `moe_interp/data/pos.py` | 1 | spaCy POS tags, subword→word→POS alignment by character offsets, input-vs-target POS |
| `moe_interp/analysis/metrics.py` | 1, 2 | Entropy, MI, NMI (incl. the proposal's `A = I(E;C)/H(C)`), JSD, lift, shuffle and token-type baselines, bootstrap CI |
| `moe_interp/analysis/linguistic.py` | 1 | Expert × POS tables, utilization, per-POS routing entropy, baselines, summary CSV/JSON |
| `moe_interp/analysis/modality.py` | 2 | Image vs text utilization, entropy, JSD, per-expert modality preference, MaxVio |
| `moe_interp/analysis/ablation.py` | 3 | Expert disable / swap with router frozen, loss change by target POS, swap matrix, `S` |
| `moe_interp/analysis/quality.py` | 6 | Cross-entropy, perplexity, per-POS loss, dependency-free BLEU-4 |
| `moe_interp/analysis/pipeline.py` | 1, 2, 4 | One call: all tables + figures per model + λ comparison plots |
| `moe_interp/visualization/plots.py` | — | Expert × POS heatmaps (conditional / lift), POS composition bars, modality bars/heatmap, λ plots |
| `moe_interp/adapters/base.py` | 7 | `RoutingSource` / `InterventionCapable` protocols, `FileAdapter`, `ModelAdapter` |
| `moe_interp/adapters/nndl_project.py` | 7 | Adapter for the team checkpoints (records + interventions, no changes to team code) |
| `moe_interp/data/synthetic.py` | — | Labelled synthetic routing records for smoke tests (never results) |
| `scripts/train_control.py` | 4 / control | Trains the team model with `--image-condition shuffled|zero` by wrapping its `train.py` |

Not re-implemented on purpose (already in the team repo): the model, DINO feature
extraction, COCO training, Q1 object alignment (IoU), Q4 class-level patch
interventions, CIDEr, routing-map / top-9 figures. Use `external/nndl_project/moe/eval_models.py` for those.

## Install

```bash
git clone --recurse-submodules https://github.com/S2chloeS2/moe-interpretability-toolkit
cd moe-interpretability-toolkit
uv venv .venv --python 3.13 && uv pip install -p .venv/bin/python -r requirements.txt -e .
.venv/bin/python -m spacy download en_core_web_sm
```
(`pip install -r requirements.txt -e .` works too. The team code additionally needs
`timm pycocotools pycocoevalcap nltk` for feature extraction and its own evaluation.)

## Smoke test (CPU, no COCO, no checkpoints)

```bash
bash scripts/smoke_test.sh          # pytest + synthetic end-to-end run into results/synthetic/
```
This exercises every analysis on synthetic records and runs the team adapter,
the per-POS ablation and the control training on a fake COCO with a
random-weight team checkpoint. Outputs under `results/synthetic/` are labelled
`SYNTHETIC` and are not findings.

### What the smoke test produces (synthetic data, not findings)

| Expert × POS, P(expert \| POS) | POS composition per expert |
|---|---|
| ![](docs/figures/synthetic_expert_pos_heatmap.png) | ![](docs/figures/synthetic_expert_linguistic_bars.png) |

| Expert utilization by modality | A = I(E;POS)/H(POS) vs λ (one point per seed) |
|---|---|
| ![](docs/figures/synthetic_modality_bars.png) | ![](docs/figures/synthetic_lambda_A_input.png) |

Test status (CPU): see `docs/figures/pytest_output.txt`.

## Real data: three commands

Requires from the team: `runs/<name>/ckpt.pt`, `vocab.json`, `feats/val.npy`, `feats/val_ids.json`,
and COCO `annotations/captions_val2017.json`.

```bash
# 1. checkpoints -> routing records (val2017, 1000 images x 5 captions by default)
python scripts/export_records.py runs/lam1e-2_s0 runs/lam0_s0 --coco ~/coco --feats feats --vocab vocab.json --out records

# 2. Experiments 1 + 2 + quality, figures, λ comparison (one row per model in summary_by_model.csv)
python scripts/run_analysis.py records/*.parquet --out results/team --n-perm 500

# 3. Experiment 3: per-POS disable / swap on held-out captions
python scripts/run_ablation.py runs/lam1e-2_s0 --coco ~/coco --feats feats --vocab vocab.json --out results/team --n-images 300
```
`scripts/fetch_and_analyze.sh <run>` runs all three on one run pulled from the GCP VM, and
`scripts/aggregate_conditions.py` turns the per-run summaries into per-condition
mean / sd / 95 % CI, Welch tests and the dot plot above.

## Control conditions (GPU)

Same architecture, data, optimizer, schedule and seeds as the team's `train.py`;
only the image features fed to the decoder change.

```bash
cd <team working dir with feats/>          # same layout as the team's README
python <toolkit>/scripts/train_control.py --image-condition shuffled --name shuf_lam1e-2_s0 --lam 0.01 --seed 0 --coco ~/coco
python <toolkit>/scripts/train_control.py --image-condition zero     --name zero_lam1e-2_s0 --lam 0.01 --seed 0 --coco ~/coco
bash <toolkit>/scripts/run_control_all.sh   # real seed 0 + both controls x 3 seeds, resumable
```
`shuffled` pairs every caption with the features of a different image (fixed
derangement); `zero` replaces the features with zeros. The resulting checkpoints
are analysed with the same three commands as the team's `real` runs. `export_records.py` and
`run_ablation.py` analyse each run under the condition it was trained with
(`--image-condition auto`: `zero_*` runs see zero features, `shuf_*` runs a fixed
derangement of the val images); pass `--image-condition real` to override. See
`docs/methodology.md` for how to read the comparison and `docs/gcp_runbook.md` for the VM.

## Repository layout

```
moe_interp/         package: data/ (schema, pos, synthetic) · analysis/ · visualization/ · adapters/
scripts/            CLIs: make_synthetic, run_analysis, export_records, run_ablation, train_control,
                    run_control_all, vm_bootstrap, fetch_and_analyze, aggregate_conditions, smoke_test
tests/              pytest (CPU); tests/fake_coco.py builds the fake fixture
configs/            experiment grids (control conditions)
notebooks/          Colab quickstart
docs/               control results (+ CSVs, figure), methodology & limitations, integration guide, GCP runbook
external/           team repository as a git submodule (read-only)
results/            outputs (git-ignored)
```

## Schema (one row per decoder position)

`sample_id, model_id, seed, lambda_lb, position, token_id, token_text, modality
(image|text|special), word_index, pos, target_token_id, target_token_text,
target_pos, expert_id, router_probs, patch_row, patch_col, loss`.
POS categories: `NOUN VERB ADJ ADV PRON DET PREP OTHER`, plus `IMAGE`,
`SPECIAL` (bos/eos) and `NONE` (no target). Any PyTorch MoE can plug in by
writing such rows; see `docs/integration_guide.md`.

## Status and known gaps

* Done: toolkit (Experiments 1, 2, 3, 6 + adapter), CPU test suite, control trainings (7 runs),
  seed-aggregated comparison. Every-epoch checkpoints are kept in the project's GCS bucket
  (`docs/gcp_runbook.md`).
* Not done: Experiment 5 (per-expert word-to-image attention); `real` with seeds 1-2 and
  with λ ∈ {0, 0.001}; running the toolkit on the teammates' own checkpoints (same commands,
  once the files are shared).
