# Control-condition results (2026-12-12, 3 seeds per condition)

Nine captioning-MoE runs trained from scratch on one L4 (same recipe as the team model:
DINO ViT-S/16 patch features, 3-layer decoder, MoE at block 1, 8 experts top-1, λ_lb = 0.01, 4 epochs):

| condition | image features during training | seeds |
|---|---|---|
| real | true DINO features | 0, 1, 2 |
| shuffled | features of a *different* image (fixed derangement) | 0, 1, 2 |
| zero | all-zero features | 0, 1, 2 |

Each model is evaluated under its own training image condition on 1,000 COCO val images
(`scripts/fetch_and_analyze.sh`), then aggregated with `scripts/aggregate_conditions.py`.
Raw per-run numbers: `conditions_runs.csv`; mean / sd / 95 % CI: `conditions_summary.csv`;
Welch t-tests between every pair of conditions (n = 3 each): `conditions_tests.csv`.

![one dot per seed](figures/conditions_by_seed.png)

## Means over 3 seeds, with Welch p-values

| metric | real | shuffled | zero | real vs shuf | real vs zero | shuf vs zero |
|---|---|---|---|---|---|---|
| val cross-entropy (nats) / PPL | 2.14 / 8.5 | 2.64 / 14.0 | 2.64 / 13.9 | <0.001 | <0.001 | 0.06 |
| H_expert_norm / top-expert share | 0.98 / 0.20 | 0.99 / 0.15 | 0.98 / 0.17 | | | |
| MI(expert; input POS) bits | 1.16 | 1.15 | 1.25 | 0.91 | 0.14 | 0.34 |
| z vs token-type baseline (input POS) | 9.7 ± 1.3 | 10.8 ± 2.4 | 10.3 ± 0.8 | 0.55 | 0.54 | 0.78 |
| MI(expert; target POS) bits | 0.72 | 0.55 | 0.76 | **0.033** | 0.30 | **0.016** |
| z vs token-type baseline (target POS) | 3.2 ± 0.7 | 0.7 ± 1.2 | 3.8 ± 0.7 | **0.044** | 0.31 | **0.024** |
| image-vs-text routing JSD (bits) | 0.016 | 0.005 | 0.017 | 0.021 | 0.99 | 0.27 |
| experts used by both modalities (of 8) | 7.7 | 8.0 | 7.3 | | | |
| ablation S (all 9 runs reliable) | 5.24 | 4.98 | 4.71 | 0.37 | 0.22 | 0.50 |
| mean disable cost / swap cost (nats) | 0.25 / 1.29 | 0.30 / 1.49 | 0.31 / 1.46 | | | |

(± = sd over seeds.)

## What this says

1. **POS-based expert specialisation does not come from the image.** Alignment between the
   routed expert and the *input* token's POS is far above the token-type baseline in every
   condition (z ≈ 8–13) and does not differ between conditions (all p > 0.5), including when
   the model never sees a real image (zero) or sees a wrong one (shuffled). The experts
   divide roles on the *language* side; this answers the TA's question directly.
2. **No image-vs-text expert split in any condition.** Routing distributions for image and
   text positions are nearly identical (JSD ≤ 0.03 bits; 7–8 of 8 experts shared). The
   balance loss, not the modality, decides which experts the image patches go to.
3. **Alignment with the *next* token's POS is the one condition-dependent effect.** It is
   significant with real images (z ≈ 3.2) and with zero images (z ≈ 3.8), and these two do
   not differ (p = 0.31); it collapses to baseline with mismatched images (z ≈ 0.7; p = 0.04
   vs real, p = 0.02 vs zero). A plausible reading: the router anticipates upcoming syntax
   from the language context, and a *wrong* image injects noise that blurs that predictive
   signal, whereas a real image or no image leaves it intact.
4. **Experts are not interchangeable in any condition** (S ≈ 4.7–5.2: routing a token to
   another expert costs more than disabling its expert), and the most-affected POS differs
   across experts within each run (see `ablation_<run>/`).
5. **Image features matter for the task but not for the routing structure.** Real images
   lower cross-entropy by 0.5 nats (PPL 8.5 vs 14), yet entropy, usage balance and ablation
   cost of the experts are the same across conditions.

Caveats: n = 3 seeds per condition, so the 95 % CIs are wide and only the largest
contrasts reach significance; the shuffled condition has the highest seed variance on
the input-POS metrics (z 8.4–13.2); which expert takes which role is seed-dependent, so
expert indices are never pooled across seeds. Every-epoch checkpoints for all runs are
kept in the project bucket (see `gcp_runbook.md`) for matched-loss comparisons later.
