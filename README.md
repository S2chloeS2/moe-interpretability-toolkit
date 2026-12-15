# MoE Interpretability Toolkit

Language-side analysis and control experiments for the COMS 4776 vision-language
MoE project *"Do MoE Experts Divide Roles on Image Tokens?"*. The team model
([`JHshin6688/nndl_project`](https://github.com/JHshin6688/nndl_project)) is
pinned at `external/nndl_project`; this repository does not replace its training
or evaluation code.

## Start with your task

| Task | Go to |
|---|---|
| Check a new checkpoint | [Teammate guide, Task 1](docs/guide_ko.md#task-1-새-checkpoint-기본-분석) |
| Compare seeds, λ values, or image conditions | [Teammate guide, Task 2](docs/guide_ko.md#task-2-여러-run-비교와-조건별-집계) |
| Run expert disable/swap | [Teammate guide, Task 3](docs/guide_ko.md#task-3-expert-disable--swap-ablation) |
| Train shuffled/zero controls | [Teammate guide, Task 4](docs/guide_ko.md#task-4-control-condition-학습) |
| Reuse functions or support another model | [Integration guide](docs/integration_guide.md) |
| Check team-model compatibility | [Compatibility](docs/compatibility.md) |
| Read findings | [Control results](docs/control_results.md) |
| Understand metrics and limitations | [Methodology](docs/methodology.md) |

## Findings in one screen

Nine runs of the team recipe (MoE in the middle decoder block, 8 experts, λ = 0.01),
trained from scratch with **real**, **shuffled** (another image's features) or
**zero** image features, 3 seeds each. Full tables, tests and caveats:
[`docs/control_results.md`](docs/control_results.md).

| metric (mean over 3 seeds) | real | shuffled | zero |
|---|---|---|---|
| val perplexity | 8.5 | 14.0 | 13.9 |
| POS specialization of the router, z vs word-identity baseline | 9.7 | 10.8 | 10.3 |
| alignment with the *next* word's POS, z | 3.2 | 0.7 | 3.8 |

*z* is how many standard deviations the observed expert–POS mutual information
sits above what word identity alone would produce; 0 means no specialization,
above 3 is clear.

1. **Expert specialization by POS does not come from the image.** It is equally
   strong with real, shuffled and zero images.
2. **The only image-dependent effect is alignment with the next word's POS:**
   present with real and zero images, gone with mismatched images.
3. **Images matter for the task, not for the routing structure:** perplexity
   8.5 vs 14, but expert usage, balance and ablation cost do not differ.
4. **Noun experts split by sentence role (subject vs object of a preposition),
   not by what the noun depicts**, in every run including zero-image ones.
5. **The specialization is in place after epoch 1**; later epochs only improve
   caption loss.

![control conditions, one dot per seed](docs/figures/conditions_by_seed.png)

## Install and verify

Run from the toolkit repository root:

```bash
git clone --recurse-submodules https://github.com/S2chloeS2/moe-interpretability-toolkit
cd moe-interpretability-toolkit
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -e .
.venv/bin/python -m spacy download en_core_web_sm
bash scripts/smoke_test.sh
```

Python `>=3.10`. The CPU smoke test needs no COCO data or checkpoint. It writes
labelled synthetic outputs to `results/synthetic/`; these are tests, not findings.

If cloned without submodules, run `git submodule update --init --recursive`.
This restores the commit recorded by this repository. Do not use a remote-tracking
submodule update when reproducing the reported experiments.

## Checkpoint quickstart

Required inputs:

```text
runs/<name>/ckpt.pt
vocab.json
feats/val.npy
feats/val_ids.json
<coco>/annotations/captions_val2017.json
```

```bash
# 1. checkpoint -> routing records (default: 1,000 val images)
.venv/bin/python scripts/export_records.py runs/<name> \
  --coco <coco> --feats feats --vocab vocab.json --out records

# 2. descriptive POS/modality analysis and teacher-forced quality
.venv/bin/python scripts/run_analysis.py records/<name>.parquet \
  --out results/<name> --n-perm 200

# 3. functional expert disable/swap (GPU recommended)
.venv/bin/python scripts/run_ablation.py runs/<name> \
  --coco <coco> --feats feats --vocab vocab.json \
  --out results/ablation_<name> --n-images 300
```

Important outputs:

| Output | Meaning |
|---|---|
| `records/<name>.parquet` | reusable position-level routing dataset |
| `results/<name>/summary_by_model.csv` | one row per model |
| `results/<name>/<name>/linguistic_summary.json` | POS MI and null baselines |
| `results/<name>/<name>/expert_utilization_text.csv` | expert usage |
| `results/<name>/<name>/quality_summary.json` | teacher-forced CE/PPL |
| `results/ablation_<name>/<name>/ablation_summary_text.json` | intervention summary |

## Scope and ownership

| Concern | Canonical implementation |
|---|---|
| Model, COCO training, DINO features, CIDEr, object/patch analyses | team submodule |
| Routing export from the pinned team checkpoint | toolkit team adapter |
| POS/token-type baselines, modality analysis, reusable tables/plots | toolkit |
| Text expert disable/swap with frozen routing | toolkit using team intervention hooks |
| Shuffled/zero training controls | toolkit wrapper around pinned team `train.py` |
| Reported findings | `docs/control_results.md` |

Overlapping team and toolkit analyses are not separate contributions. The
toolkit's distinct contribution is language-side controls, baselines,
interventions, and a reusable analysis interface.

## Repository map

```text
moe_interp/    schema, POS alignment, metrics, analyses, plots, adapters
scripts/       export, analysis, ablation, control-training CLIs
tests/         CPU tests and fake team-model fixture
docs/          teammate guide, integration, compatibility, methodology, results
external/      pinned team submodule; treat as read-only
results/       generated outputs; git-ignored
```

Research claims and figures are kept out of this implementation overview beyond
the summary above. See [control results](docs/control_results.md) and
[methodology](docs/methodology.md).
