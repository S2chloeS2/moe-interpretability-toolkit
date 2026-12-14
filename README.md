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

## Start here (where is what)

| You want to… | Go to |
|---|---|
| see the **results** (tables, figures, conclusions) | this page, next section; details in [`docs/control_results.md`](docs/control_results.md) |
| run the toolkit on **your own checkpoint** | [`docs/guide_ko.md`](docs/guide_ko.md) (한국어, step by step) · [`docs/integration_guide.md`](docs/integration_guide.md) (English) |
| know **what each metric means** | [`docs/methodology.md`](docs/methodology.md) |
| find the **code** for a metric | [`moe_interp/analysis/metrics.py`](moe_interp/analysis/metrics.py) (math) · [`linguistic.py`](moe_interp/analysis/linguistic.py) (POS) · [`modality.py`](moe_interp/analysis/modality.py) (image vs text) · [`ablation.py`](moe_interp/analysis/ablation.py) (disable/swap) |
| see how the team model is **wrapped** | [`moe_interp/adapters/nndl_project.py`](moe_interp/adapters/nndl_project.py) |
| **train** a control condition or re-run everything on GCP | [`scripts/train_control.py`](scripts/train_control.py) · [`docs/gcp_runbook.md`](docs/gcp_runbook.md) |
| get the **checkpoints / CSVs** behind the numbers | CSVs in [`docs/`](docs/); checkpoints in the project bucket (see runbook) |

## Results: the control experiment (Dec 2026)

Nine runs of the team recipe trained from scratch on one L4 (`scripts/run_control_all.sh`):
`real` (true DINO features), `shuffled` (features of a different image) and `zero`
(all-zero features), 3 seeds each. Each is evaluated under its own condition on 1,000
COCO val images; seeds are aggregated with `scripts/aggregate_conditions.py`.
Full table, Welch tests and caveats: [`docs/control_results.md`](docs/control_results.md).

| metric (mean over 3 seeds) | real | shuffled | zero | real vs shuf | shuf vs zero |
|---|---|---|---|---|---|
| val perplexity | 8.5 | 14.0 | 13.9 | <0.001 | 0.06 |
| z of I(expert; **input** POS) vs token-type baseline | 9.7 | 10.8 | 10.3 | 0.55 | 0.78 |
| z of I(expert; **target** POS) vs token-type baseline | 3.2 | 0.7 | 3.8 | **0.04** | **0.02** |
| image-vs-text routing JSD (bits) | 0.016 | 0.005 | 0.017 | 0.02 | 0.27 |
| ablation score S (all runs reliable) | 5.2 | 5.0 | 4.7 | 0.37 | 0.50 |

![control conditions, one dot per seed](docs/figures/conditions_by_seed.png)

1. **Expert specialization by POS does not come from the image.** The router aligns with
   the input token's POS far above the token-type baseline in every condition, with no
   difference between conditions, including with no image at all. The division of labor
   is on the language side.
2. **No image-vs-text expert split in any condition**: image and text positions use the same
   experts (7-8 of 8 shared, JSD < 0.03 bits).
3. **The only condition-dependent effect is alignment with the *next* token's POS**: present
   with real and with zero images (which do not differ), gone with mismatched images.
4. Images matter for the task (PPL 8.5 vs 14) but not for the routing structure (entropy,
   balance and ablation cost are the same across conditions).
5. **Within the nouns, experts split by sentence role, not by what the noun depicts**: every run
   has a *subject* noun expert and a *prepositional-object* noun expert (z ≈ 23–33 vs the
   token-type baseline, all conditions; `scripts/noun_context.py`).
6. **The specialization is in place after epoch 1** and barely changes afterwards, while caption
   loss keeps falling until epoch 3 (`scripts/epoch_specialization.py`).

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
| `scripts/noun_context.py` | 1 (follow-up) | Noun positions only: expert vs sentence role (subject / prep-object / compound tail), token-type baseline |
| `scripts/epoch_specialization.py` | 1 (follow-up) | Experiment 1 + CE on per-epoch checkpoints: when does specialization appear? |

Not re-implemented on purpose (already in the team repo): the model, DINO feature
extraction, COCO training, Q1 object alignment (IoU), Q4 class-level patch
interventions, CIDEr, routing-map / top-9 figures. Use `external/nndl_project/moe/eval_models.py` for those.

## How to use this toolkit in the team project (check · reuse · adapt)

**Check your own runs** (after training, before any experiment):
```bash
python scripts/export_records.py runs/<name> --coco coco --feats feats --vocab vocab.json --out records
python scripts/run_analysis.py records/<name>.parquet --out results/<name>
```
- did training work? → `results/<name>/<name>/quality_summary.json` (PPL ≈ 8–9 with real images at λ = 0.01)
- did the balance loss act? → `expert_utilization_text.csv` (λ = 0 runs collapse onto one expert; λ = 0.01 ≈ 1/8 each)
- are experts POS-specialized in *your* setting (e.g. MoE in block 1)? → `linguistic_summary.json` → `baselines.token_type_input.z`
- is the structure stable across seeds? → compare `pos_given_expert_input.csv` of the three seeds (expert *indices* differ, roles repeat)

**Reuse pieces without the rest:**
- `moe_interp.analysis.metrics.token_type_baseline(expert, category, token_id, mi_stat)` — the
  word-identity control for any expert-vs-label MI (drop it into your own POS analysis; without it
  "the router just memorises words" cannot be excluded).
- `scripts/aggregate_conditions.py` — mean / sd / 95 % CI / Welch tests / seed dot-plot over any set of
  runs; give it one row per model and it also works for the image-swap or occlusion results.
- `moe_interp.data.schema` — one row per decoder position (`sample_id, position, token_text, modality,
  pos, target_pos, expert_id, router_probs, loss`). Save intervention outputs in this schema and every
  table and figure here runs on them unchanged.
- `moe_interp.visualization.plots` — `expert_pos_heatmap`, `expert_linguistic_bars`, `lambda_comparison`
  for a consistent figure style across the report.

**Adapt it to your code:**
- Any MoE model: implement `RoutingSource.routing_records()` from `moe_interp/adapters/base.py` (one
  DataFrame in the schema) and Experiments 1, 2 and 4 run; add `InterventionCapable` for Experiment 3.
  `adapters/nndl_project.py` is the worked example (loads the checkpoint, no changes to the team code).
- New training conditions: `scripts/train_control.py` shows how to change what the model sees at
  training time by wrapping `train.py` (one monkey-patched batch function), and how to keep
  per-epoch checkpoints for `scripts/epoch_specialization.py`.
- Text-only routing variant (image positions bypass the router): mark image rows with `expert_id = -1`
  in the adapter; Experiment 2 is then skipped and everything else applies.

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
scripts/            CLIs: export_records -> run_analysis -> run_ablation (one model);
                    aggregate_conditions (many models); noun_context, epoch_specialization (follow-ups);
                    train_control, run_control_all, vm_bootstrap, fetch_and_analyze (GCP); make_synthetic, smoke_test
tests/              pytest (CPU); tests/fake_coco.py builds the fake fixture
configs/            experiment grids (control conditions)
notebooks/          Colab quickstart
docs/               control results (+ CSVs, figures), methodology & limitations, team guide (ko) + integration guide (en), GCP runbook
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

* Done: toolkit (Experiments 1, 2, 3, 6 + adapter), CPU test suite, control trainings (9 runs),
  seed-aggregated comparison (3 seeds x 3 conditions), noun sentence-role follow-up (9 runs),
  per-epoch specialization (seed 0 of each condition). Every-epoch checkpoints are kept in the project's GCS bucket
  (`docs/gcp_runbook.md`).
* Not done: Experiment 5 (per-expert word-to-image attention); controls at λ ∈ {0, 0.001};
  running the toolkit on the teammates' own checkpoints (same commands, once the files are shared).
  The team model is moving to a variant where image positions bypass the router (a dedicated
  image FFN, text-only routing); the adapter needs a small update for that, and the modality
  analysis (Experiment 2) does not apply to it.
